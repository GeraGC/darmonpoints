\\ Class-group and orientation labels of stored optimal embeddings (Rickards' thesis, Sections 4.4-4.5), and the
\\ permutations of the stored indices induced by the normalizer of the order. Read after qquadratic.gp; wrapped by
\\ embedding_labels.py.
\\
\\ Conventions
\\ - An embedding is a Q-Quadratic Qelt: the image of (D%2 + sqrt(D))/2 in the basis 1, i, j, k of Q. Two embeddings
\\   are equivalent when conjugate by a norm 1 unit of O (qa_conjnorm(.., 1)), as for the stored lists of qa_embed.
\\ - w_q (q | disc(Q) * level) is an element of O of reduced norm +q^e, q^e || disc(Q) * level; it normalizes O and is unique modulo the norm 1 units,
\\   so its action on equivalence classes is well defined. w_S is the product of the w_q, q in S (any order: two
\\   orders differ by a norm 1 unit of O). u is an element of O of reduced norm -1.
\\ - The label of E[i] relative to E[1] is [S, c]: S the primes at which the orientations of E[1] and E[i] differ
\\   (qa_ordiffer), c the position in F = bqf_ncgp_lexic(D)[3] of the class of the oriented form
\\   Q_{w_S E[1] w_S^-1, E[i]} (qa_conjqf), i.e. E[i] = F[c] . (w_S E[1] w_S^-1) (Rickards, Thm 4.5.4).

\\ Index j with e equivalent to E[j], or 0.
el_locate(Q, ord, E, e) = for (j = 1, #E, if (qa_conjnorm(Q, ord, e, E[j], 1), return(j))); 0;

\\ 1 if w normalizes O (w O w^-1 = O, tested on a Z-basis: both orders are maximal or of the same level).
el_normalizes(Q, ord, w) =
{
  my(B = ord[1], wi = qa_inv(Q, w));
  for (k = 1, 4, if (!qa_isinorder(Q, ord, qa_mul(Q, qa_mul(Q, w, B[, k]~), wi)), return(0)));
  1;
}

\\ An element of O of reduced norm n that normalizes O, by search over the coefficient box [-bd, bd]^4 in the basis
\\ of O, or 0. (n = -1: a unit, which normalizes O.) In a maximal order every element of norm q | disc(Q) normalizes
\\ O, but in an Eichler order of level q most elements of norm q do not (they give U_q, not W_q: e.g. 60 of the 64 of
\\ norm 7 in the box for B = 6, N = 7), so the first one of norm n is not enough.
el_normelt(Q, ord, n, bd = 6) =
{
  my(B = ord[1], v);
  forvec(c = vector(4, i, [-bd, bd]), v = (B * c~)~;
    if (qa_norm(Q, v) == n && (n < 0 || el_normalizes(Q, ord, v)), return(v)));
  0;
}

\\ Permutation (vector of indices) of E induced by e -> f(e), or 0 if some image is not in E.
el_perm(Q, ord, E, f) =
{
  my(P = vector(#E));
  for (i = 1, #E, P[i] = el_locate(Q, ord, E, f(E[i])); if (!P[i], return(0)));
  P;
}

\\ Position of the class of the form q in F, after removing its content (q and F[k] have the same discriminant).
el_classpos(q, F) = bqf_isequiv(q / content(q), F);

\\ Full table of the stored list E of embeddings of discriminant D into O; P = [[q, q^e]] for q^e || disc(Q) * level:
\\ [numemb, F, mult, labels, rawpos, contents, W, u, perms, pairclass]
\\ - numemb = qa_numemb(Q, ord, D); F, mult the classes and multiplication table (mult[i][j] = position of F[i]F[j]);
\\ - labels[i] = [S, c] as above; rawpos[i] the class position of Q_{E[1], E[i]} / content, contents[i] its content;
\\ - W = [[q, w_q]] for q in P, u the norm -1 unit;
\\ - perms = [["w_q", P], ..., ["w_inf", P], ["bar", P]] (P[i] = j: the operation sends E[i] to E[j]);
\\ - pairclass[i][j] = class position of Q_{E[i], E[j]} when E[i], E[j] have the same orientation, 0 otherwise.
el_table(Q, ord, P, D, E) =
{
  my(n = #E, G = bqf_ncgp_lexic(D), F = G[3], h = #F, mult, W, u, base, labels, rawpos, contents, perms, pc, S, w, q);
  mult = vector(h, i, vector(h, j, bqf_isequiv(bqf_comp(F[i], F[j]), F)));
  W = vector(#P, k, my(x = el_normelt(Q, ord, P[k][2])); if (x == 0, x = el_normelt(Q, ord, P[k][2], 10));
    if (x == 0 || !el_normalizes(Q, ord, x), error("no w_", P[k][1])); [P[k][1], x]);
  u = el_normelt(Q, ord, -1);
  if (u == 0, u = el_normelt(Q, ord, -1, 10));
  if (u == 0, error("no unit of norm -1"));
  labels = vector(n); rawpos = vector(n); contents = vector(n);
  for (i = 1, n,
    S = qa_ordiffer(Q, ord, E[1], E[i]);
    w = [1, 0, 0, 0];
    for (k = 1, #W, if (setsearch(Set(S), W[k][1]), w = qa_mul(Q, w, W[k][2])));
    base = qa_conjby(Q, E[1], w);
    labels[i] = [S, el_classpos(qa_conjqf(Q, ord, base, E[i])[1], F)];
    q = qa_conjqf(Q, ord, E[1], E[i])[1];
    contents[i] = content(q);
    rawpos[i] = el_classpos(q, F));
  perms = vector(#W, k, my(x = W[k][2]); [Str("w_", W[k][1]), el_perm(Q, ord, E, e -> qa_conjby(Q, e, x))]);
  perms = concat(perms, [["w_inf", el_perm(Q, ord, E, e -> qa_conjby(Q, e, u))], ["bar", el_perm(Q, ord, E, e -> qa_conj(e))]]);
  pc = vector(n, i, vector(n, j, if (#qa_ordiffer(Q, ord, E[i], E[j]) == 0, el_classpos(qa_conjqf(Q, ord, E[i], E[j])[1], F), 0)));
  [qa_numemb(Q, ord, D), F, mult, labels, rawpos, contents, W, u, perms, pc];
}

\\ qa_sortedembed rows located in E: [[S, [indices]]] (indices of E, in the class positions of the row), or 0.
el_sorted_located(Q, ord, D, E) =
{
  my(T = qa_sortedembed(Q, ord, D));
  if (T == 0, return(0));
  vector(#T[, 1], r, [T[r, 1], vector(#T[r, 2], i, el_locate(Q, ord, E, T[r, 2][i]))]);
}
