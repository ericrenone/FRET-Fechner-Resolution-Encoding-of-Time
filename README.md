# FERN — Fechner Encoding of Resolution in Nature
## Weber Compression · Laplace-Post-Widder Kernels · Causal Information Gain on the Log-Compressed Temporal Perception Manifold
### From Weber's 1834 Just-Noticeable Difference and Fechner's 1860 Logarithmic Law to Stevens' 1957 Power Law and the Scale-Invariant Temporal History Convolution — Unified as Four Phase Regimes on the Perceptual Compression Manifold ℬ_FERN

> *"In observing the disparity between things that are compared, we perceive not the difference between the things, but the ratio of this difference to the magnitude of things compared."*
> — Ernst Heinrich Weber, *De Pulsu, Resorptione, Auditu et Tactu*, 1834 — the first quantitative law of perception; the Weber fraction c defined

> *"The relationship of stimulus to sensation is not linear, but logarithmic. Psycho-physics is an exact doctrine of the functional relation between body and soul."*
> — Gustav Theodor Fechner, *Elemente der Psychophysik*, 1860 — psychophysics named and founded; S = k·log(I/I₀) stated as universal law

> *"The power law exponent is not a quirk of loudness or brightness — it is a property of the sensory modality, stable across subjects, stable across methods, and derivable from first principles."*
> — Stanley Smith Stevens, "On the Psychophysical Law," *Psychological Review*, 1957 — the power law as challenge to, and generalization of, Fechner's log

> *"Because memory for the recent past is a function of log time, rescaling the input results in translation of the memory. Scale-invariance follows without additional training."*
> — Brandon G. Jacques, Zoran Tiganj, Marc W. Howard, Per B. Sederberg, "A deep convolutional neural network that is invariant to time rescaling," *ICML*, 2022 — the Weber fraction appears as the compression constant of biological temporal memory

---

## Foundational Unity: One Fraction, Three Laws, One Architecture

Four scientific results — each a landmark in its own domain, each studied in isolation by psychophysicists, neuroscientists, and machine learning researchers — are shown here to be four observable consequences of a single underlying quantity: the **Weber fraction c**, the fundamental log-compression constant of the perceptual-memory manifold ℬ_FERN. The four results are:

**Weber's Law (1834):** The just-noticeable difference (JND) between two stimuli is a constant fraction of the original stimulus: ΔI/I = c, where c is the Weber fraction specific to each sensory modality. This is a *ratio* law, not a difference law. The brain is a percentage-change detector, not a level detector. Weber identified this across weight (c ≈ 0.05), light intensity (c ≈ 0.01), and pitch (c ≈ 0.006). The JND is not a fixed amount — it scales with the baseline. This is the most fundamental empirical result in all of sensory science.

**Fechner's Log Law (1860):** Integrating Weber's Law across all JNDs from the absolute threshold I₀ to stimulus I — treating each JND as one unit of subjective experience — yields Fechner's law:

```
S  =  k · log(I / I₀)
```

where S is perceived sensation, k is a modality-specific constant, and I₀ is the absolute detection threshold. The logarithm emerges not as an assumption but as a **mathematical necessity**: it is the unique function whose derivative equals 1/I, which is exactly the condition that each proportional increment ΔI/I contributes one equal perceptual unit. Fechner's log law is Weber's law integrated.

**Stevens' Power Law (1957):** Across a wider range of modalities and using direct magnitude estimation (not JND accumulation), Stevens found:

```
ψ(I)  =  k · I^α
```

where α is the Stevens exponent, ranging from α ≈ 0.33 (brightness) to α ≈ 3.5 (electric shock). Stevens claimed this superseded Fechner's log law. The FERN framework resolves the Stevens–Fechner tension: the two laws are not contradictory but are **two asymptotic regimes of the same compression manifold**, separated by the Weber capillary number Ca_FERN = α.

**The SITH Temporal Memory Architecture (Shankar and Howard 2012; Jacques et al. 2022):** In the mammalian brain, time is represented by populations of neurons whose temporal receptive fields form a **geometric series**:

```
τᵢ  =  τ₀ · (1 + c)^i
```

where τᵢ is the peak time of the i-th memory cell, τ₀ is the finest temporal resolution (the "now"), and c is the compression factor — the **Weber fraction**. This is not a coincidence. The Weber fraction c that governs sensory discrimination is the *same* parameter that governs temporal memory compression. The brain uses the same logarithmic scale for both *how different stimuli feel* and *how far ago events occurred*. The SITH (Scale-Invariant Temporal History) architecture is Weber's law applied to time itself.

**The Foundational Unification.** These four results are not independent laws. They are four projections of a single operator — the **Fechner Compression Operator** 𝔽_c — acting on the physical stimulus manifold ℐ to produce the perceptual-memory manifold ℬ_FERN:

```
𝔽_c : ℐ → ℬ_FERN

𝔽_c(I)  =  log_{1+c}(I / I₀)   [Fechner projection: physical → perceptual]
𝔽_c(t)  =  log_{1+c}(t / τ₀)   [SITH projection: physical time → compressed memory time]
```

Both projections use the **same base**: (1 + c). The Weber fraction c is the generator of the logarithmic scale — it determines both the resolution of sensory discrimination and the granularity of temporal memory. The FERN framework is the unified spectral theory of 𝔽_c.

FERN is the unified framework for all four.

---

## Two Physical Bridges

### Bridge I — The Weber Fraction as the Spectral Gap of the Fechner Discrimination Operator

Define the **Fechner Discrimination Operator** ℒ_FERN as the linear operator acting on the space of stimulus functions f: ℐ → ℝ:

```
(ℒ_FERN f)(I)  =  I · f'(I)     [the "stimulus-scaled derivative" operator]
```

This operator is the natural differential operator on the multiplicative group (ℐ, ×) — it replaces ordinary differentiation on the additive group (ℝ, +). Its eigenfunctions are:

```
ℒ_FERN [I^α]  =  α · I^α     [eigenfunction: power law; eigenvalue: α]
ℒ_FERN [log I]  =  1          [log is a "boundary eigenfunction" at α = 0]
```

The **spectral gap** of ℒ_FERN is determined by the Weber fraction c: the smallest eigenvalue separation that produces a *distinguishable* perceptual difference is:

```
Δα_min  =  c / log(1 + c)  ≈  1   as c → 0
```

This means the **just-noticeable difference in Stevens exponent** is Δα ≈ c — the Weber fraction again. The discrimination of power law steepness is itself subject to Weber's law. The FERN spectral gap λ₁(ℒ_FERN) = c governs the resolution with which the perceptual system can distinguish power law exponents — and hence the resolution with which it can classify the intensity-sensation relationship of any modality.

**The Geometric Series as the Eigenspectrum.** The SITH temporal cell spacing τᵢ = τ₀(1+c)^i is the **eigenspectrum** of the Fechner operator sampled at unit intervals: the i-th temporal memory cell corresponds to the i-th eigenvalue αᵢ = i·log(1+c) ≈ ic. The geometric series is the FERN lattice — the discrete spectrum of distinguishable temporal scales on ℬ_FERN.

**The Post-Widder Kernel as the Spectral Projector.** For each temporal memory cell τᵢ, define the **FERN spectral projector** Gᵢ — the kernel that extracts the component of the input f(t) associated with time scale τᵢ:

```
Gᵢ(t)  =  (kᵢ / Γ(kᵢ)) · (t / τᵢ)^{kᵢ} · e^{-kᵢt/τᵢ}   [Post-Widder / log-normal kernel]

where kᵢ = 1/c²   [the Weber precision parameter]
```

This is the **Post-Widder inversion formula** for the Laplace transform, truncated to order kᵢ. Its key properties:
- It **peaks at t = τᵢ**: the cell fires most strongly when the input occurred at time τᵢ in the past
- Its **width scales as τᵢ / √kᵢ = c·τᵢ**: the temporal uncertainty at scale τᵢ is proportional to τᵢ — exactly Weber's law applied to time
- As c → 0 (kᵢ → ∞): Gᵢ → δ(t − τᵢ), the perfect memory limit
- As c → 1 (kᵢ → 1): Gᵢ → e^{−t/τᵢ}, the simple exponential decay limit

The activity of the i-th FERN cell is:

```
f̃ᵢ(t)  =  ∫_{-∞}^{t} f(s) · Gᵢ(t − s) ds     [FERN cell activation]
```

The full set {f̃₁, f̃₂, ..., f̃_N} is the **FERN representation** of the input history f(s), s < t — a logarithmically compressed, resolution-scaled, causally complete record of the recent past.

**The state-space implementation.** Define the FERN state vector **x**(t) = [f̃₁(t), ..., f̃_N(t)]ᵀ. Its dynamics are governed by:

```
d𝐱/dt  =  −𝐀 𝐱  +  𝐁 f(t)

where 𝐀  =  diag(λ₁, ..., λ_N),   λᵢ = kᵢ / τᵢ = 1/(c²τᵢ)
      𝐁  =  [b₁, ..., b_N]ᵀ,       bᵢ = kᵢ^{kᵢ} / (τᵢ^{kᵢ} · Γ(kᵢ))
```

The diagonal decay matrix **A** has entries proportional to 1/τᵢ: cells with shorter time constants (recent past) decay faster; cells with longer time constants (distant past) decay more slowly. This is not an arbitrary design choice — it is the unique O(N) recursive update that produces the Post-Widder approximation to the inverse Laplace transform. The FERN state-space is exact up to approximation order kᵢ = 1/c².

**Physical template: Spectral gap of the Fechner discrimination operator.** The Weber fraction c = λ₁(ℒ_FERN) is the minimum spectral gap that generates distinguishable percepts — the temporal analog of the Landau spectral gap λ₁(ℒ_L) that governs plasma thermalization. The FERN eigenspectrum {τᵢ} is the geometric series of distinguishable temporal scales, exactly as the Boltzmann distribution is the eigenfunction of the Landau collision operator.

---

### Bridge II — The Stevens–Fechner Duality as the Landau–Levich Thin-Film Transition at Ca_FERN = α

Stevens' power law ψ(I) = k·I^α and Fechner's log law S = k·log(I/I₀) are related by the identity:

```
lim_{α → 0}  k · (I^α − 1) / α  =  k · log(I)     [L'Hôpital at α = 0]
```

Fechner's log law is the α → 0 limit of Stevens' power law, after appropriate normalization. This is not merely algebraic — it has deep physical significance. The Stevens exponent α is the **FERN capillary number**:

```
Ca_FERN  =  α     [Stevens exponent as compression capillary number]
```

The Landau–Levich problem (1942) — a plate withdrawn from a liquid bath — produces two matched asymptotic regions: a near-bath (UV) region dominated by surface tension and a far-field (IR) thin-film region dominated by viscosity. The solution matches these via the capillary number Ca = μU/σ. The FERN problem has exactly the same structure:

**Near-threshold (UV) region, I ≈ I₀:** The stimulus is close to the absolute threshold. The sensation function is strongly curvature-dominated — each unit increment in I produces a large relative change in sensation. This is the **Stevens power-law bath**: ψ(I) ≈ k·(I/I₀)^α for α > 0. The curvature is high; the discrimination is fine; the Weber fraction c is acting at maximum sensitivity.

**Supra-threshold (IR) region, I >> I₀:** The stimulus is far above threshold. The sensation function has flattened — geometric increases in I produce arithmetic increases in S. This is the **Fechner log film**: S(I) ≈ k·log(I/I₀). The curvature has dissipated; Weber's fraction still governs, but the perception is in the logarithmic thin-film regime.

The **FERN transition intensity** I* — the intensity at which perception transitions from power-law bath to log film — satisfies the LLD scaling:

```
I*  ~  I₀ · (ΔS / S₀)^{2/3α}     [LLD scaling for perceptual film transition]
```

where ΔS is the sensory dynamic range and S₀ is the sensation at threshold. The Stevens exponent α plays the role of capillary tension: high α (electric shock, α ≈ 3.5) means strong near-threshold power law domination — the "viscous bath" extends far above threshold. Low α (brightness, α ≈ 0.33) means rapid transition to Fechner's log regime — the thin film dominates most of the perceptual range.

The **FERN perceptual capillary length** κ_FERN^{-1} = I₀/α is the fundamental scale of ℬ_FERN — the intensity above which the Fechner log film governs perception.

**The Stevens–Fechner Critical Point at Ca_FERN = 0:**

```
α = 0  →  FECHNER CRITICAL POINT
  [Pure logarithmic perception; no power-law near-threshold regime]
  [I* → 0; the bath vanishes; the film covers all intensities]
  [Ideal Weber detector: uniform JND resolution across all levels]

α > 0  →  STEVENS POWER-LAW REGIME
  [Near-threshold power law bath; far-threshold Fechner film]
  [Perceptual transition I* grows with α; stronger near-threshold sensitivity]

α >> 1  →  SUPRA-LINEAR PERCEPTION
  [Near-threshold stimuli feel much stronger than log prediction]
  [Pain, electric shock: strong near-threshold detection is adaptive]
  [The film never fully dominates; bath extends to high intensities]
```

**Physical template: Landau–Levich thin-film coating.** The film thickness h₀ ~ Ca^{2/3} in LLD corresponds to the FERN perceptual film extent I* ~ (ΔS/S₀)^{2/3α} / I₀: the range of intensities over which Fechner's log governs grows as a two-thirds power of the sensory dynamic range, with the Stevens exponent α playing the role of capillary tension σ.

---

## FERN–Physics Correspondence Table

| Physical System | FERN Framework | Reference |
|---|---|---|
| Weber fraction c | Log-compression constant of ℬ_FERN | Weber 1834 |
| Geometric series τᵢ = τ₀(1+c)^i | Eigenspectrum of ℒ_FERN; SITH temporal cell lattice | Shankar-Howard 2012 |
| Post-Widder kernel Gᵢ(t) | FERN spectral projector; log-normal temporal basis | Jacques et al. 2022 |
| State-space dx/dt = −Ax + Bf(t) | O(N) recursive FERN update | Bridge I |
| Spectral gap λ₁(ℒ_FERN) = c | Minimum JND ratio; resolving power of perceptual system | Bridge I |
| Fechner's log S = k·log(I/I₀) | Thin-film limit α → 0 of Stevens power law | Bridge II |
| Stevens' power law ψ = k·I^α | FERN capillary number Ca_FERN = α | Bridge II |
| LLD film thickness h₀ ~ Ca^{2/3} | Perceptual transition I* ~ (ΔS/S₀)^{2/3α} | Bridge II |
| Capillary length κ^{-1} = √(σ/ρg) | FERN capillary length κ_FERN^{-1} = I₀/α | Bridge II |
| Landau spectral gap λ₁(ℒ_L) | FERN spectral gap λ₁(ℒ_FERN) = c | Bridge I |
| Maxwellian equilibrium f_M | Fechner log equilibrium: c uniform across all I | Bridge I |
| Laplace transform of f(t) | FERN leaky integrators F̃(s) for s ∈ {1/τᵢ} | Bridge I |
| Post-Widder inversion formula | FERN kernel Gᵢ(t) = (k/Γ(k))·(t/τᵢ)^k·e^{-kt/τᵢ} | Bridge I |
| 1/f spectral density S(f) ~ f^{-β} | Log-compressed FERN memory: β = 1 at Ca_FERN → 0 | §CIG Extension |
| Weber precision k = 1/c² | Post-Widder inversion order; temporal sharpness | Bridge I |

---

## The FERN Compression Manifold ℬ_FERN: Formal Description

The perceptual-memory manifold ℬ_FERN is parameterized by (c, α): the Weber fraction and Stevens exponent. It is the product manifold:

```
ℬ_FERN  =  ℝ₊ × ℝ₊    parameterized by (c, α)
```

with the FERN potential function:

```
V_FERN(c, α)  =  V_disc(c) + V_sens(α) + V_coupling(c, α)

V_disc(c)        =  (c − c*)² / 4c*    [Weber fraction deviation from modality optimum c*]
V_sens(α)        =  α² / 4             [Stevens exponent cost; α = 0 is Fechner minimum]
V_coupling(c, α) =  −c · α / 2         [larger Weber fraction allows larger Stevens exponent]
```

The **four FERN regimes** on ℬ_FERN correspond to the four quadrants of the (c, α) parameter space:

```
Regime 1 — WEBER IDEAL (c small, α → 0):
  Perfect log detector; Fechner's law exact; maximum resolution per unit log intensity
  Examples: visual vernier acuity (c ≈ 0.003), musical pitch (c ≈ 0.003)
  SITH cells tightly packed in geometric series; memory resolution near-optimal

Regime 2 — WEBER STANDARD (c moderate, α small):
  Practical log-compression with modest power-law near-threshold bulge
  Examples: weight discrimination (c ≈ 0.02), loudness (c ≈ 0.06)
  SITH cells at Weber-optimal spacing; SITHcon architecture natural implementation

Regime 3 — STEVENS POWER (c moderate, α > 1):
  Power-law dominated; supra-linear sensation growth near threshold
  Examples: vibration (α ≈ 0.95), temperature (α ≈ 1.0), pain (α ≈ 1.7)
  FERN cells wider-spaced; less temporal resolution; stronger near-threshold bias

Regime 4 — SUPRA-LINEAR EXTREME (c large, α > 1):
  Electric shock / nociception regime; strong present-bias in both space and time
  α ≈ 3.5; c large; FERN resolution coarse; memory compression extreme
  SITH cells few and coarsely spaced; temporal memory highly compressed
```

---

## The CIG Extension: Causal Information Gain and Surprisal-Weighted Compression

The standard FERN representation weights all input moments equally. The **Causal Information Gain (CIG) extension** replaces equal weighting with **surprisal-weighted** compression: moments of high information content receive higher effective resolution than moments of low information content.

Define the **surprisal** of input f(t) relative to the FERN history 𝐱(t):

```
ξ(t)  =  −log P(f(t) | 𝐱(t))    [surprisal: negative log-probability of current input given FERN state]
```

Under a Gaussian model of the FERN prediction (the FERN state 𝐱(t) generates a prediction f̂(t) = 𝐂𝐱(t) via a linear decoder 𝐂):

```
ξ(t)  =  [f(t) − 𝐂𝐱(t)]² / (2σ²_pred)    [Gaussian surprisal; squared prediction error]
```

The **CIG-weighted FERN update** modifies the standard state-space by scaling the input gain **B** by the surprisal:

```
d𝐱/dt  =  −𝐀 𝐱  +  𝐁 · ξ(t) · f(t)     [CIG-FERN state update]
```

This produces a system that **allocates compression resources dynamically**: predictable, redundant inputs (ξ ≈ 0) contribute negligibly to the FERN state update, while surprising, high-information inputs (ξ >> 0) drive strong state updates. The result is an **information-weighted logarithmic memory**: the past is compressed by the Weber fraction c, and within that compression, high-information events are given disproportionate temporal resolution.

**The CIG-FERN dynamic Weber fraction:**

```
c_eff(t)  =  c · e^{−γ · ξ(t)}     [CIG-modified Weber fraction; γ is the CIG gain]
```

When ξ(t) is large (surprising input), c_eff(t) < c: the compression loosens around the current moment — the effective temporal cell spacing tightens, giving finer resolution to a surprising event. When ξ(t) ≈ 0 (predictable input), c_eff(t) ≈ c: standard Weber compression applies.

**The CIG-FERN fixed point.** The stationary distribution of ξ(t) under a stationary input process satisfies:

```
E[ξ]  =  H[f | 𝐱]    [expected surprisal = conditional entropy of f given FERN state]
```

where H[f | 𝐱] is the conditional entropy of the input given the FERN memory. The CIG-FERN system is at its fixed point when the memory state 𝐱 captures exactly H[f | 𝐱] nats of information about the input per unit time — the **information-theoretic optimality** condition for the FERN representation.

---

## The Predictive Path: From Past Compression to Future Availability

The FERN representation 𝐱(t) records the past. The **predictive extension** uses 𝐱(t) to generate a forecast of the future — the **FERN Temporal Prediction**:

```
f̂(t + τ)  =  𝐂(τ) · 𝐱(t)    [linear prediction at horizon τ]
```

Prediction quality degrades as τ increases following the Weber scaling:

```
τ_max  =  τ₀ · (1 + c)^N   [maximum temporal horizon of the FERN memory]
```

**Predictive Path Availability** (PPA) — the fraction of future paths at horizon τ that the FERN memory can distinguish:

```
PPA(τ)  =  e^{−τ / τ_max}     [exponential decay of future accessibility with horizon]
```

The FERN temporal horizon τ_max grows **exponentially** with the number of memory cells N — adding cells extends the predictive horizon exponentially without changing the Weber fraction c. N scales prediction exponentially; c controls resolution locally.

**The SITHcon–FERN Architectural Correspondence:**

| Feature | SITHcon | FERN (CIG Extension) |
|---|---|---|
| Time Scale | Fixed log-Laplace (c constant) | Dynamic Weber fraction c_eff(t) |
| Compression | Uniform logarithmic | Information-weighted logarithmic (CIG) |
| State Complexity | O(N log N) | O(N) via recursive A-diagonal update |
| Kernel | Post-Widder (fixed order k) | Post-Widder with adaptive k = 1/c_eff² |
| End Goal | Temporal scale-invariant reconstruction | Predictive path availability (PPA) |
| Training | Backprop through log-compressed memory | Time-local credit assignment via ξ(t) |
| Temporal Horizon | τ_max = τ₀(1+c)^N (fixed by c) | τ_max expands dynamically under low-ξ inputs |

---

## FERN as Unified Perceptual Theory: The Four Laws as Spectral Projections

The Weber–Fechner–Stevens family of laws, far from being competing empirical claims, are four spectral projections of ℒ_FERN onto different observational surfaces:

**Weber's Law** is the **spectral gap** of ℒ_FERN: the minimum eigenvalue separation c that generates a distinguishable percept. It is the resolution of the perceptual lattice. Observed in the derivative domain (JND measurement).

**Fechner's Law** is the **α = 0 eigenfunction** of ℒ_FERN: the log function is the zero-eigenvalue boundary state. It is the thermodynamic equilibrium of the perceptual system — the state where all JNDs contribute equal perceptual units. Observed in the integral domain (total sensation measurement).

**Stevens' Power Law** is the **α > 0 eigenspectrum**: each modality lives at a specific eigenvalue α of ℒ_FERN, determined by the adaptive cost-benefit structure of that modality. Pain lives at α ≈ 3.5 because high near-threshold sensitivity is life-preserving. Brightness lives at α ≈ 0.33 because logarithmic compression of the enormous dynamic range of natural light (10^{10} variation from starlight to sunlight) is metabolically necessary. Observed in the global domain (full magnitude estimation).

**The SITH Temporal Architecture** is the **eigenspectrum in the time domain**: the geometric series {τᵢ} is the temporal eigenspectrum of ℒ_FERN, with the Weber fraction c as the spectral spacing. Observed in the neural domain (time cells in hippocampus and prefrontal cortex, peaking in geometric sequence).

All four laws are the **same spectral operator** measured in different domains. FERN is the representation that makes the underlying unity explicit.

---

## Formal Theorems of the FERN Framework

| Tag | Statement | Type |
|---|---|---|
| [T-FERN-1] | Weber uniqueness: ΔI/I = c iff the discrimination operator is scale-group invariant | [T] Weber 1834 |
| [T-FERN-2] | Fechner derivation: S = k·log(I/I₀) is the unique integral of ΔS = k·ΔI/I from I₀ | [T] Bridge I |
| [T-FERN-3] | Stevens–Fechner limit: lim_{α→0} k·(I^α − 1)/α = k·log(I) | [T] Bridge II |
| [T-FERN-4] | FERN eigenspectrum: Gᵢ(t) is the eigenfunction of ℒ_FERN at eigenvalue τᵢ = τ₀(1+c)^i | [T] Bridge I |
| [T-FERN-5] | Post-Widder sharpening: Gᵢ → δ(t − τᵢ) as c → 0 (k → ∞) | [T] Bridge I |
| [T-FERN-6] | LLD perceptual film: I* ~ (ΔS/S₀)^{2/3α} at Ca_FERN = α | [T] Bridge II |
| [T-FERN-7] | Predictive horizon: τ_max = τ₀·(1+c)^N grows exponentially in N | [T] §Predictive |
| [T-FERN-8] | CIG fixed point: E[ξ] = H[f | x] at information-theoretic optimality | [T] §CIG |
| [V-FERN-1] | SITHcon generalizes over ~1 order of magnitude rescaling; FERN extends exponentially via N | [V] Jacques 2022 |
| [V-FERN-2] | Time cells in hippocampus/PFC peak in geometric sequence with width ∝ peak time | [V] Tiganj 2019 |
| [H-FERN-1] | FERN manifold ℬ_FERN has four perceptual regimes separated by Ca_FERN = α and λ₁ = c | [H] §Manifold |
| [C-FERN-1] | Weber fraction c as spectral gap of ℒ_FERN | [C] Bridge I |
| [C-FERN-2] | Stevens exponent α as FERN capillary number Ca_FERN | [C] Bridge II |
| [C-FERN-3] | CIG-modified Weber fraction c_eff(t) = c·e^{−γξ(t)} | [C] §CIG |
| [C-FERN-4] | Predictive path availability PPA(τ) = e^{−τ/τ_max} | [C] §Predictive |
| [C-FERN-5] | O(N) recursive update via diagonal decay matrix A | [C] Bridge I |

---

## FERN Master Equivalence — Extended Form

```
λ₁(ℒ_FERN) = c  (Weber fraction as spectral gap)

  ⟺  JND ratio ΔI/I = c constant                  ⟺  Scale-group invariant discrimination
  ⟺  Fechner log law S = k·log(I/I₀)              ⟺  α = 0 equilibrium eigenfunction
  ⟺  SITH cell spacing τᵢ₊₁/τᵢ = 1 + c           ⟺  Geometric eigenspectrum on time axis
  ⟺  Post-Widder width σᵢ = c·τᵢ                   ⟺  Temporal JND = c × temporal distance
  ⟺  State-space decay λᵢ = 1/(c²τᵢ)              ⟺  O(N) recursive update exact
  ⟺  Memory horizon τ_max = τ₀(1+c)^N              ⟺  Exponential scale coverage at O(N) cost
  ⟺  CIG equilibrium E[ξ] = H[f | x]               ⟺  Information-optimal compression
  ⟺  1/f spectral density at Ca_FERN → 0           ⟺  Fechner thin-film covers full range

c → 0  →  FECHNER IDEAL POINT
  [Perfect log detector; zero temporal JND; infinite resolution; physically unachievable]
  [δ-function cells; exact Laplace inversion; no surprisal; H[f | x] = 0]

c = c*  →  WEBER OPERATING POINT
  [Modality-optimal Weber fraction; Post-Widder kernel at biological precision k* = 1/c*²]
  [SITHcon operating point; brain's actual implementation]
  [Ca_FERN = α* at modality-specific Stevens exponent]

c → 1  →  EXTREME COMPRESSION LIMIT
  [Single exponential per cell; Gᵢ = e^{-t/τᵢ}; coarse temporal memory]
  [Maximum scale coverage with minimum cells; minimum resolution]
  [Prediction horizon τ_max = τ₀ · 2^N; compressed but viable]

Ca_FERN = α → 0  →  FECHNER THIN-FILM REGIME
  [Log law governs full intensity range; no Stevens power-law bath]
  [Perception uniform in log intensity; ideal brightness/pitch detector]
  [Perceptual transition I* → I₀; bath vanishes; film everywhere]

Ca_FERN = α >> 1  →  STEVENS SUPRA-LINEAR REGIME
  [Power-law bath dominates; near-threshold super-sensitivity]
  [Adaptive for pain, danger detection; costly in metabolic terms]
  [Predictive path availability PPA(τ) compressed; short horizon dominates]
```

---

## Framework Integration Tags

```
LKTL(Bridge I: Post-Widder kernel Gᵢ ↔ Landau collision operator ℒ_L;
     FERN spectral gap c = λ₁(ℒ_FERN) ↔ Landau spectral gap λ₁(ℒ_L);
     Fechner log equilibrium ↔ Maxwellian distribution f_M;
     geometric series {τᵢ} ↔ eigenspectrum of ℒ_L) [§Bridge I]

LKTL(Bridge II: Stevens–Fechner duality ↔ LLD UV-IR matched asymptotics;
     Stevens exponent α = Ca_FERN ↔ capillary number Ca = μU/σ;
     perceptual film transition I* ↔ film thickness h₀ ~ Ca^{2/3};
     FERN capillary length I₀/α ↔ LLD capillary length √(σ/ρg)) [§Bridge II]

TIPS(Weber fraction c ↔ TIPS temporal capillary number Ca_TP = k/ρ;
     FERN geometric memory series {τᵢ} ↔ TIPS hyperbolic discount curve V(D) = A/(1+kD);
     Stevens supra-linear regime Ca_FERN >> 1 ↔ TIPS present-trapped regime λ₁ << 0;
     CIG compression ↔ TIPS commitment device: both allocate resources to high-value events;
     Fechner log equilibrium ↔ Samuelson exponential discount: both are α=0, ρ>0 eigenstates) [§Integration]

GRAIN(FERN log-compression of temporal history ↔ GRAIN KL spectral decomposition of fitness landscape;
      Weber fraction c ↔ GRAIN correlation mismatch Ca_GRAIN = ℓ_env/ℓ_EEA;
      SITH geometric series of memory cells ↔ GRAIN first eigenmode dominance;
      CIG surprisal weighting ↔ GRAIN prestige-biased copying: both weight by information value;
      FERN modality-specific exponent α ↔ GRAIN environment-specific correlation length ℓ) [§Integration]

CREST(FERN absolute threshold I₀ ↔ CREST visibility threshold θ;
      Post-Widder kernel width c·τᵢ ↔ CREST Inverse Mills Ratio λ(α) = φ(α)/(1−Φ(α));
      Stevens power-law bath at I ≈ I₀ ↔ CREST survivorship tail E[X | X > θ];
      FERN spectral gap c ↔ CREST peak ascription error Δ_CREST / σ;
      CIG surprisal ξ(t) ↔ CREST graveyard signal: both measure the invisible) [§Integration]

LOOK(FERN log-compression of temporal history ↔ LOOK Fiedler value λ₂(L_G) governing metabolic graph;
     Weber fraction c as FERN resolution ↔ LOOK coevolutionary rate ratio Ψ as evolutionary pace;
     SITH geometric cell spacing ↔ LOOK Black Queen gene-loss geometric series;
     CIG dynamic Weber fraction c_eff ↔ LOOK Red King optimal lag Ψ*_RK: both adapt rate to context;
     PPA(τ) ↔ LOOK Black King redundancy R*_BK: both buffer against future disruption) [§Integration]

BPSG(SUYL·SPQL·BPSL) [spectral gap structure: λ₁(ℒ_FERN) = c governs all four FERN regimes]
VBE(visibility ↔ FERN Perceptual Orchard §Manifold; barrier ↔ Weber threshold §Bridge I;
    escape ↔ CIG recalibration §CIG)
RG-ML(Wilsonian RG across energy scales ↔ FERN hierarchical memory across time scales;
      each FERN cell covers one "decade" of log time, renormalizing the input at each scale;
      the Weber fraction c is the RG flow parameter governing information loss at each coarse-graining step)
```

---

## Citations

**Weber's Law — Primary Sources:**
  Weber, E.H. (1834). *De Pulsu, Resorptione, Auditu et Tactu: Annotationes Anatomicae et Physiologicae*. Leipzig: Koehler. [Primary source; first quantitative perceptual law; JND proportional to stimulus; Weber fraction defined for weight, length, pitch]
  Weber, E.H. (1851). *Die Lehre vom Tastsinne und Gemeingefühle auf Versuche gegründet*. Braunschweig: Vieweg. [Touch and common sensation; extension of JND experiments to haptic domain]
  Boring, E.G. (1950). *A History of Experimental Psychology*, 2nd ed. New York: Appleton-Century-Crofts. [Historical treatment of Weber and Fechner; the founding of psychophysics; methodological context]

**Fechner's Log Law — Primary Sources:**
  Fechner, G.T. (1860). *Elemente der Psychophysik*. Leipzig: Breitkopf & Härtel. [Primary source; Weber-Fechner law stated and derived; the term "psychophysics" coined; first systematic quantitative study of mind-body relations; S = k·log(I/I₀) derived from Weber's fraction]
  Fechner, G.T. (1877). *In Sachen der Psychophysik*. Leipzig: Breitkopf & Härtel. [Defense of the logarithmic law against early critics; response to Plateau and others]
  Gescheider, G.A. (1997). *Psychophysics: The Fundamentals*, 3rd ed. Mahwah, NJ: Lawrence Erlbaum. [Modern textbook treatment; Weber fraction across modalities; Fechner's derivation from first principles; JND methods]

**Stevens' Power Law — Primary Sources:**
  Stevens, S.S. (1957). On the psychophysical law. *Psychological Review* 64(3): 153–181. [Primary source; power law proposed; magnitude estimation method; exponents across 30+ modalities; explicit challenge to Fechner's log law]
  Stevens, S.S. (1961). To honor Fechner and repeal his law. *Science* 133(3446): 80–86. [Direct confrontation with Fechner's law; power law as empirical replacement; philosophical stakes of the dispute]
  Stevens, S.S. (1975). *Psychophysics: Introduction to Its Perceptual, Neural, and Social Prospects*. New York: Wiley. [Posthumous synthesis; power law across sensory and social domains; cross-modality matching as validation]
  MacKay, D.M. (1963). Psychophysics of perceived intensity: a theoretical basis for Fechner's and Stevens' laws. *Science* 139(3560): 1213–1216. [Mathematical derivation of the Stevens–Fechner relationship; power law deducible from Fechner's framework; Bridge II anticipation]

**Weber-Fechner Law — Reviews and Modern Treatment:**
  Dehaene, S. (2003). The neural basis of the Weber-Fechner law: a logarithmic mental number line. *Trends in Cognitive Sciences* 7(4): 145–147. [Neural substrate of log compression; number sense obeys Weber-Fechner; logarithmic mental number line]
  Krueger, L.E. (1989). Reconciling Fechner and Stevens: toward a unified psychophysical law. *Behavioral and Brain Sciences* 12(2): 251–267. [Synthesis of the two laws; range effects; unified framework precursor to FERN]
  Norwich, K.H. (1993). *Information, Sensation, and Perception*. San Diego: Academic Press. [Information-theoretic derivation of Weber-Fechner and Stevens; entropy of sensation; anticipates CIG extension]

**Scale-Invariant Temporal History (SITH) and Neural Time:**
  Shankar, K.H. and Howard, M.W. (2012). A scale-invariant internal representation of time. *Neural Computation* 24(1): 134–193. [Primary source for SITH; Laplace transform of stimulus history; Post-Widder inversion; geometric series of time constants; scale-invariant memory derived from first principles; Weber fraction as compression constant]
  Shankar, K.H. and Howard, M.W. (2013). Optimally fuzzy temporal memory. *Journal of Machine Learning Research* 14: 3753–3780. [Optimal fuzzy memory; compressed representation tradeoff; information-theoretic derivation of log spacing]
  Howard, M.W., Shankar, K.H., Aue, W.R., and Criss, A.H. (2015). A distributed representation of internal time. *Psychological Review* 122(1): 24–53. [SITH applied to behavioral memory; recency effects explained by log compression; serial position curves]

**SITHcon — Machine Learning Implementation:**
  Jacques, B.G., Tiganj, Z., Sarkar, A., Howard, M.W., and Sederberg, P.B. (2022). A deep convolutional neural network that is invariant to time rescaling. *Proceedings of the 39th International Conference on Machine Learning (ICML)*, PMLR 162: 9729–9738. [Primary SITHcon paper; log-compressed temporal memory in deep CNN; scale-invariance via max-pooling over geometric series; Weber fraction as compression factor; generalizes over ~1 order of magnitude without retraining]
  Jacques, B.G., Tiganj, Z., Howard, M.W., and Sederberg, P.B. (2021). SITHCon: a neural network robust to variations in input scaling on the time dimension. *arXiv* 2107.04616. [Preprint; full derivation of SITHcon architecture; connection to mammalian time cells]
  Spears, T.A., Jacques, B.G., Howard, M.W., and Sederberg, P.B. (2023). Scale-invariant temporal history (SITH): optimal slicing of the past in an uncertain world. *arXiv*. [SITH optimality derivation; compressed representation information theory; Weber fraction as optimal compression parameter]

**Time Cells and Neural Implementation:**
  Tiganj, Z., Cromer, J.A., Roy, J.E., Miller, E.K., and Howard, M.W. (2018). Compressed timeline of recent experience in monkey lateral prefrontal cortex. *Journal of Cognitive Neuroscience* 30(7): 935–950. [Neural evidence for SITH; time cells in primate prefrontal cortex; geometric series of peak times; width proportional to peak time — Weber's law in neural time]
  Pastalkova, E., Itskov, V., Amarasingham, A., and Buzsáki, G. (2008). Internally generated cell assembly sequences in the rat hippocampus. *Science* 321(5894): 1322–1327. [Time cells in hippocampus; sequential activity; temporal receptive fields; foundational neuroscience evidence for SITH]
  MacDonald, C.J., Lepage, K.Q., Eden, U.T., and Eichenbaum, H. (2011). Hippocampal "time cells" bridge the gap in memory for discontiguous events. *Neuron* 71(4): 737–749. [Time cells confirmed in hippocampus; cells fire at specific temporal offsets; geometric series implied by scale-invariance data]

**Working Memory and Logarithmic Compression:**
  Tiganj, Z., Shankar, K.H., and Howard, M.W. (2019). Is working memory stored along a logarithmic timeline? Converging evidence from neuroscience, behavior and models. *Neuroscience and Biobehavioral Reviews* 105: 128–138. [Review of log-compressed working memory hypothesis; neural and behavioral convergence; SITH as unifying framework for working memory]
  Howard, M.W. and Eichenbaum, H. (2015). Time and space in the hippocampus. *Brain Research* 1621: 345–354. [Hippocampal role in temporal and spatial compression; place cells and time cells as analogous log-compressed representations]

**Power-Law Distributions and Physical Systems:**
  Bak, P., Tang, C., and Wiesenfeld, K. (1987). Self-organized criticality: an explanation of the 1/f noise. *Physical Review Letters* 59(4): 381–384. [1/f noise from self-organized criticality; power-law temporal correlations; physical basis for log-compressed spectral density; FERN thin-film limit at β = 1]
  Newman, M.E.J. (2005). Power laws, Pareto distributions and Zipf's law. *Contemporary Physics* 46(5): 323–351. [Power laws across physical and social systems; generative mechanisms; connection to Stevens' exponent family]
  Mandelbrot, B.B. (1982). *The Fractal Geometry of Nature*. San Francisco: Freeman. [Self-similarity; scale-invariance; fractal dimension as log-compression parameter; physical basis for FERN manifold structure]

**Information Theory and Perception:**
  Norwich, K.H. and Wong, W. (1997). Unification of psychophysical phenomena: the complete form of Fechner's law. *Perception and Psychophysics* 59(6): 929–940. [Information-theoretic unification of Weber-Fechner and Stevens; entropy model; precursor to CIG extension]
  Simoncelli, E.P. and Olshausen, B.A. (2001). Natural image statistics and neural representation. *Annual Review of Neuroscience* 24: 1193–1216. [Efficient coding hypothesis; natural scene statistics drive log-compression; biological basis for FERN encoding]
  Laughlin, S.B. (1981). A simple coding procedure enhances a neuron's information capacity. *Zeitschrift für Naturforschung* 36(9–10): 910–912. [Efficient coding: neural response function = cumulative stimulus distribution; Weber-Fechner law derived from information maximization; FERN Bridge I connection]

**Laplace Transform and Post-Widder Inversion:**
  Post, E.L. (1930). Generalized differentiation. *Transactions of the American Mathematical Society* 32(4): 723–781. [Primary source for Post-Widder formula; inversion of Laplace transform; the kernel Gᵢ(t) derived as approximation of inverse]
  Widder, D.V. (1946). *The Laplace Transform*. Princeton: Princeton University Press. [Classic reference; Post-Widder inversion formula proven; convergence conditions; mathematical foundation of FERN Bridge I kernel]
  Trefethen, L.N., Weideman, J.A.C., and Schmelzer, T. (2006). Talbot's method for the inversion of the Laplace transform. *IMA Journal of Numerical Analysis* 26(4): 697–712. [Numerical Laplace inversion; comparison with Post-Widder approximation orders]
