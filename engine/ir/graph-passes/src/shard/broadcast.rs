//! Broadcast-operand permute fallback for head-split row ops.

use super::coalesce::insert_before;
use super::summed_k::{Tx, count_uses, refresh_regions};
use super::{
    Fit, Whole, adopt, collect_split, insert_sum, open, returns, retype_node, settle, whole_weight,
};
use tessera_graph::{
    DimExpr, Graph, Node, NodeId, Numerics, Op, Placement, Shape, Stage, TensorType, View,
};

/// Whether `id` is an RMS-normalized activation (optionally reshaped).
fn is_rms(g: &Graph, mut id: NodeId) -> bool {
    if let Op::View(View::Reshape(_)) = &g.node(id).op {
        id = g.node(id).args[0];
    }
    matches!(
        &g.node(id).op,
        Op::Row(r) if r.0.last().is_some_and(|s| matches!(s, Stage::Rms { .. }))
    )
}

/// Whether `args` form `r + r * weight` for an RMS-normalized `r`.
pub(super) fn gain_add(g: &Graph, args: &[NodeId]) -> bool {
    let [a, b] = args else {
        return false;
    };
    let scales = |base: NodeId, prod: NodeId| {
        let p = g.node(prod);
        is_rms(g, base)
            && matches!(&p.op, Op::Row(r) if r.0 == [Stage::Mul])
            && matches!(
                p.args.as_slice(),
                [x, w] if (*x == base && matches!(g.node(*w).op, Op::Weight(_)))
                    || (*w == base && matches!(g.node(*x).op, Op::Weight(_)))
            )
    };
    scales(*a, *b) || scales(*b, *a)
}

/// Binary row op whose split axis clashes with expand.
fn find_clash(g: &Graph, at: usize) -> Option<(NodeId, NodeId, u32)> {
    let node = &g.nodes[at];
    let Op::Row(r) = &node.op else {
        return None;
    };
    if !matches!(r.0.as_slice(), [Stage::Mul] | [Stage::Add]) || node.args.len() != 2 {
        return None;
    }
    let check = |x: NodeId, o: NodeId| {
        let (xt, ot) = (&g.node(x).ty, &g.node(o).ty);
        let Placement::Split { axis, .. } = xt.placement else {
            return None;
        };
        let rank = xt.rank();
        let inner = axis > 0 && (axis as usize) + 1 < rank;
        let ok = inner
            && ot.placement == Placement::Replicated
            && ot.rank() == rank
            && peel_expand(g, o, axis).is_some();
        ok.then_some((x, o, axis))
    };
    check(node.args[0], node.args[1]).or_else(|| check(node.args[1], node.args[0]))
}

/// Whether node `at` clashes with an expanded broadcast.
pub(super) fn is_clash(g: &Graph, at: usize) -> bool {
    find_clash(g, at).is_some()
}

/// Peels trailing expands until one expands `axis`.
fn peel_expand(g: &Graph, mut id: NodeId, axis: u32) -> Option<(NodeId, Vec<(u32, DimExpr)>)> {
    let mut outer = Vec::new();
    loop {
        let Op::View(View::Expand { axis: ax, to }) = &g.node(id).op else {
            return None;
        };
        if *ax == axis {
            return Some((g.node(id).args[0], outer));
        }
        outer.push((*ax, to.clone()));
        id = g.node(id).args[0];
    }
}

/// Inserts `node` after `at` inside every enclosing region.
fn insert_inside(g: &mut Graph, at: NodeId, node: Node) {
    let new = NodeId(at.0 + 1);
    open(g, new, node);
    let redirect = |n: &mut NodeId| *n = if *n == at { new } else { *n };
    for n in &mut g.nodes[new.0 as usize + 1..] {
        n.args.iter_mut().for_each(redirect);
    }
    for e in &mut g.entries {
        e.outputs.iter_mut().for_each(|o| redirect(&mut o.node));
    }
    for r in &mut g.regions {
        r.inputs.iter_mut().chain(&mut r.outputs).for_each(redirect);
    }
}

/// Whether reading `base` at `at` preserves every region boundary.
fn region_safe(g: &Graph, base: NodeId, o_id: NodeId, at: NodeId) -> bool {
    g.regions.iter().all(|r| {
        let base_in = r.start <= base && base < r.end;
        let at_in = r.start <= at && at < r.end;
        let o_in = r.start <= o_id && o_id < r.end;
        let leaks = base_in && !at_in && !r.outputs.contains(&base);
        let changes_named = at_in && r.named.is_some() && (!base_in || !o_in);
        !leaks && !changes_named
    })
}

/// Rewrites `at` to permute its split axis to zero.
fn rewrite_clash(g: &mut Graph, partial: &Graph, at: usize) -> Option<usize> {
    let (x_id, o_id, split_axis) = find_clash(partial, at)?;
    let (base, outer) = peel_expand(g, o_id, split_axis)?;
    if !region_safe(g, base, o_id, NodeId(at as u32)) {
        return None;
    }
    let rank = partial.node(x_id).ty.rank();
    let base_ty = partial.node(base).ty.clone();
    let mut drop_dims = base_ty.shape.0.clone();
    drop_dims.remove(split_axis as usize);
    let mut cur = NodeId(at as u32);
    let mut added_before = 0usize;

    let mut push_before = |g: &mut Graph, op: Op, args: Vec<NodeId>, ty: TensorType| -> NodeId {
        let pos = cur;
        insert_before(
            g,
            pos,
            Node {
                op,
                args,
                ty,
                numerics: None,
            },
        );
        cur.0 += 1;
        added_before += 1;
        pos
    };

    let res_ty = TensorType {
        shape: Shape(drop_dims.clone()),
        ..base_ty
    };
    let mut o_cur = push_before(
        g,
        Op::View(View::Reshape(Shape(drop_dims))),
        vec![base],
        res_ty,
    );
    for (ax, to) in outer.into_iter().rev() {
        let new_ax = if ax > split_axis { ax - 1 } else { ax };
        let mut exp_ty = g.node(o_cur).ty.clone();
        exp_ty.shape.0[new_ax as usize] = to.clone();
        o_cur = push_before(
            g,
            Op::View(View::Expand { axis: new_ax, to }),
            vec![o_cur],
            exp_ty,
        );
    }

    let to_perm: Vec<u32> = [split_axis]
        .into_iter()
        .chain(0..split_axis)
        .chain(split_axis + 1..rank as u32)
        .collect();
    let x_perm = push_before(
        g,
        Op::View(View::Permute(to_perm)),
        vec![x_id],
        partial.node(x_id).ty.clone(),
    );
    g.nodes[cur.0 as usize].args = vec![x_perm, o_cur];

    let back_perm: Vec<u32> = (1..=split_axis)
        .chain([0])
        .chain(split_axis + 1..rank as u32)
        .collect();
    let back_node = Node {
        op: Op::View(View::Permute(back_perm)),
        args: vec![cur],
        ty: partial.node(NodeId(at as u32)).ty.clone(),
        numerics: None,
    };
    insert_inside(g, cur, back_node);
    refresh_regions(g);
    Some(added_before + 1)
}

/// Retypes a clone, returning the first failing node.
fn typed_prefix(g: &Graph) -> Option<(usize, Graph)> {
    let mut out = g.clone();
    for i in 0..out.nodes.len() {
        if retype_node(&mut out, i).is_err() {
            return Some((i, out));
        }
    }
    None
}

/// Splits 2D weight `w` on axis 1 and sums users.
fn sum_weight(tried: &mut Graph, w: u32, head_in: &mut NodeId, cur_id: &mut NodeId) {
    tried.weights[w as usize].ty.placement = Placement::split(1);
    let mut users: Vec<NodeId> = (0..tried.nodes.len())
        .filter(|&i| {
            tried.nodes[i].op == Op::Matmul
                && tried.nodes[i]
                    .args
                    .get(1)
                    .is_some_and(|&a| tried.node(a).op == Op::Weight(w))
        })
        .map(|i| NodeId(i as u32))
        .collect();
    users.reverse();
    for target in users {
        insert_sum(tried, target, Some(Numerics::default()));
        if target < *head_in {
            head_in.0 += 1;
        }
        if target < *cur_id {
            cur_id.0 += 1;
        }
    }
}

/// Whether `nid` is a returning or low-rank coupled matmul.
fn coupled_down(partial: &Graph, out: &Graph, nid: NodeId) -> bool {
    let node = partial.node(nid);
    if node.op != Op::Matmul || !whole_weight(partial, node.args[1], 2) {
        return false;
    }
    let x = partial.node(node.args[0]);
    if !matches!(
        x.ty.placement,
        Placement::Split { axis, .. } if axis as usize + 1 == x.ty.rank()
    ) {
        return false;
    }
    let uses = count_uses(partial);
    returns(partial, &uses, nid)
        || partial.nodes.iter().any(|up| {
            up.op == Op::Matmul
                && up.args[0] == nid
                && matches!(
                    partial.node(up.args[1]).op,
                    Op::Weight(w)
                        if partial.weights[w as usize].ty.placement
                            != out.weights[w as usize].ty.placement
                )
        })
}

/// Rolls back `tx` and retries with broadcast-expand permutes.
#[allow(clippy::too_many_arguments)]
pub(super) fn split_broadcast(
    out: &mut Graph,
    uses: &mut Vec<u32>,
    tx: Tx,
    id: NodeId,
    has_overlay: bool,
    fit: &Fit,
    whole: &mut Vec<Whole>,
) -> Option<usize> {
    tx.rollback(out, uses);
    let (col_weights, weights) = collect_split(out, id, has_overlay)?;
    let mut head_in = out.node(id).args[0];
    let mut cur_id = id;
    let mut tried = out.clone();
    for w in col_weights {
        tried.weights[w].ty.placement = Placement::split(0);
    }
    for w in weights {
        sum_weight(&mut tried, w, &mut head_in, &mut cur_id);
    }
    let limit = out.nodes.len().max(256);
    let mut rewrites = 0usize;
    while let Some((at, partial)) = typed_prefix(&tried) {
        if rewrites < limit
            && let Some(added) = rewrite_clash(&mut tried, &partial, at)
        {
            if at <= head_in.0 as usize {
                head_in.0 += added as u32;
            }
            if at < cur_id.0 as usize {
                cur_id.0 += added as u32;
            }
            rewrites += 1;
            continue;
        }
        let nid = NodeId(at as u32);
        if coupled_down(&partial, out, nid)
            && let Op::Weight(w) = tried.node(tried.node(nid).args[1]).op
        {
            sum_weight(&mut tried, w, &mut head_in, &mut cur_id);
            continue;
        }
        break;
    }
    let settled = settle(tried, out, Some(head_in));
    if adopt(out, settled, fit, 0, Some(whole)) {
        *uses = count_uses(out);
        Some(cur_id.0 as usize + 2)
    } else {
        None
    }
}
