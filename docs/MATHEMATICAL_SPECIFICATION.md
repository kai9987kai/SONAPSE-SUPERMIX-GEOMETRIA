# Mathematical specification (implemented parts)

## Exterior product

For u, v ∈ ℝʳ the Plücker coordinates of u ∧ v are p_ij = u_i v_j − u_j v_i for i < j; there are N = r(r−1)/2 of them (r = 2, 4, 8, 16, 32, 64 gives N = 1, 6, 28, 120, 496, 2016). Properties tested: antisymmetry, u ∧ u = 0, bilinearity, p(Mu, Mv) = det(M) p(u, v) for a change of basis within the plane, and the quadratic Plücker relations p_ij p_kl − p_ik p_jl + p_il p_jk = 0 for blades.

## Factorised antisymmetric operator

g_k(u, v) = (a_kᵀu)(b_kᵀv) − (b_kᵀu)(a_kᵀv).

Identity: g_k(u, v) = Σ_{i<j} (a_k ∧ b_k)_ij (u ∧ v)_ij. Proof: (aᵀu)(bᵀv) − (bᵀu)(aᵀv) = Σ_{i,j} a_i b_j (u_i v_j − u_j v_i) = Σ_{i<j} (a_i b_j − a_j b_i)(u_i v_j − u_j v_i). So K factorised features are K linear read-outs of the Plücker vector along decomposable directions. Cost 4Kr + 2K multiplies per pair, versus 2N for the full coordinates.

## Causal multiscale mixer

z_t = W_red h_t. For each offset δ ∈ D (δ ≥ 1): f_t^δ = normalise(φ(z_t, z_{t−δ})) where φ is the full or factorised wedge; positions t < δ are invalid. g_t = Σ_δ w_{t,δ} W_out f_t^δ with w = softmax(θ) over valid offsets (θ = 0 gives a plain average). Output a_t ⊙ h_t + (1 − a_t) ⊙ g_t with a_t = σ(W_g [h_t; g_t]). Output at t depends only on h_{≤t}.

## Binary factorisation

Ŵ = Σ_paths diag(h) U diag(l) Vᵀ diag(g), U ∈ {±1}^{m×r}, V ∈ {±1}^{n×r}. Product computed as y = h ⊙ (U (l ⊙ (Vᵀ (g ⊙ x)))). Stored bits per path: r(m + n) + 16(m + n + r). For a d×d matrix, effective bpw = [2dr + 16(2d + r)] / d²; the test checks this equals the exported bits.

## Latent rotation

For orthogonal R, (UR)(VR)ᵀ = UVᵀ. Joint ITQ: X = [U′/c_U; V′/c_V] with c the RMS of each factor; repeat B = sign(XR), R = PQᵀ where XᵀB = PΣQᵀ. The objective ‖B − XR‖²_F is non-increasing (tested).
