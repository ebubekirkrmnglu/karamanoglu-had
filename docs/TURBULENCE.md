# Türbülans modelleri - matematiksel altyapı (v0.6.0)

Kod: `cpp/src/turbulence_impl.inc` (çözücü sınıfına dahil edilir). Hepsi 2B/3B, kararlı, sıkıştırılamaz, **duvar çözünürlüklü** (y+ ≈ 1);
duvar fonksiyonu kullanılmaz. Gösterim: S = √(2 S_ij S_ij), Ω = √(2 W_ij W_ij), S_ij = ½(∂u_i/∂x_j + ∂u_j/∂x_i), W_ij = ½(∂u_i/∂x_j − ∂u_j/∂x_i),
d = en yakın duvara kesin mesafe (k-d ağacı), P_k = μ_t S² (Boussinesq üretimi).

Kaynaklar (denklemler bu sayfalardan alınmıştır, sabitler aynen):
- Realizable k-ε: https://www.cfd-online.com/Wiki/Realisable_k-epsilon_model ; Shih, Liou, Shabbir, Yang, Zhu (1995), *Computers & Fluids* 24(3).
- Standart k-ε: https://www.cfd-online.com/Wiki/Standard_k-epsilon_model ; Launder & Spalding (1974).
- RNG k-ε: https://www.cfd-online.com/Wiki/RNG_k-epsilon_model ; Yakhot, Orszag ve diğ. (1992).
- Wilcox k-ω (1988): https://www.cfd-online.com/Wiki/Wilcox%27s_k-omega_model ; NASA TMR https://turbmodels.larc.nasa.gov/wilcox.html
- SST k-ω (SST-2003): https://turbmodels.larc.nasa.gov/sst.html ; Menter, Kuntz, Langtry (2003).
- Spalart-Allmaras (SA-noft2): https://turbmodels.larc.nasa.gov/spalart.html (v0.5, değişmedi).
- Duvar yakını (Enhanced Wall Treatment, iki-katman): Wolfshtein (1969), Chen & Patel (1988), Jongen (1992) - Fluent Theory Guide'daki biçim.

## 1. Realizable k-ε (Shih ve diğ. 1995)

    ∂(ρk)/∂t + ∇·(ρuk) = ∇·[(μ + μ_t/σ_k)∇k] + P_k − ρε
    ∂(ρε)/∂t + ∇·(ρuε) = ∇·[(μ + μ_t/σ_ε)∇ε] + ρ C₁ S ε − ρ C₂ ε² / (k + √(νε))

    C₁ = max(0.43, η/(η+5)),  η = S k/ε
    μ_t = ρ C_μ k²/ε,  C_μ = 1 / (A₀ + A_s U* k/ε)
    U* = √(S_ij S_ij + Ω̃_ij Ω̃_ij)   (dönmeyen eksen takımında Ω̃ = W)
    A_s = √6 cos φ,  φ = ⅓ arccos(√6 W),  W = S_ij S_jk S_ki / S̃³,  S̃ = √(S_ij S_ij)
    A₀ = 4.04, C₂ = 1.9, σ_k = 1.0, σ_ε = 1.2

Standart k-ε'dan farkı: C_μ sabit değil (gerilmelerin "gerçekleşebilir" kalması, yani normal gerilmelerin pozitif ve Schwarz eşitsizliğinin
sağlanması); ε denkleminin üretim terimi k'ya değil S'ye bağlı ve yıkım terimi k → 0'da tekil değil. Sonuç: durma noktası çevresinde k birikmesi
(standart k-ε'nın bilinen hatası) büyük ölçüde ortadan kalkar, ters basınç gradyanı ve ayrılmada daha iyi davranır.

## 2. Standart ve RNG k-ε
Standart: ε denklemi kaynağı (ε/k)(C₁ε P_k − C₂ε ρ ε); C_μ = 0.09, C₁ε = 1.44, C₂ε = 1.92, σ_k = 1.0, σ_ε = 1.3.
RNG: C₂ε* = C₂ε + C_μ η³(1 − η/η₀)/(1 + βη³), η = S k/ε; C_μ = 0.0845, C₁ε = 1.42, C₂ε = 1.68, σ_k = σ_ε = 0.7194, η₀ = 4.38, β = 0.012.

## 3. Duvar yakını: Enhanced Wall Treatment (k-ε ailesinin üçü için)
k-ε modelleri viskoz alt tabakada geçerli değildir; Fluent'teki varsayılan "Enhanced Wall Treatment" iki-katman yaklaşımı uygulanır:

    Re_y = ρ d √k / μ   (duvar mesafesine dayalı türbülans Reynolds sayısı)
    Viskoz etkili bölge (Re_y < Re_y* = 200):
        μ_t,2katman = ρ C_μ l_μ √k,   l_μ = d C_l* (1 − exp(−Re_y/A_μ))
        ε = k^{3/2} / l_ε,             l_ε = d C_l* (1 − exp(−Re_y/A_ε))
        C_l* = κ C_μ^{−3/4},  A_μ = 70,  A_ε = 2 C_l*
    Karışım: μ_t = λ μ_t,k-ε + (1 − λ) μ_t,2katman,
        λ = ½ [1 + tanh((Re_y − Re_y*)/A)],  A = |ΔRe_y| / artanh(0.98),  ΔRe_y = 20

İç bölgede ε denklemi çözülmez; ε hücrelerde iki-katman değerine ceza (penalty) terimi ile sabitlenir (λ ağırlıklı).
Serbest akımda k sönmüş olduğundan Re_y < 200 olabilir; bu durumda iki-katman ε'u çözülen ε'dan çok küçükse (ε_2k < 10⁻³ ε) bölge dış
bölge sayılır (aksi halde serbest akımda süreksizlik oluşuyordu). Duvarda k = 0 (Dirichlet), ε için sınır koşulu gerekmez (iç bölgede sabitlenir).

## 4. Wilcox k-ω (1988)

    ∂(ρk)/∂t + ∇·(ρuk) = ∇·[(μ + σ* μ_t)∇k] + P̃_k − β* ρ ω k
    ∂(ρω)/∂t + ∇·(ρuω) = ∇·[(μ + σ μ_t)∇ω] + α ρ S² − β ρ ω²
    μ_t = ρ k/ω,  α = 5/9, β = 3/40, β* = 0.09, σ = σ* = 0.5
    P̃_k = min(P_k, 10 β* ρ k ω)   (üretim sınırlayıcı; Fluent'te "Production Limiter" seçeneği)

Duvar: k = 0, ω_duvar = 10 · 6ν/(β₁ d₁²) (Menter 1993), d₁ = duvar komşu hücre merkezi - yüz mesafesi.
Not: Wilcox modeli serbest akım ω değerine duyarlıdır (literatürde bilinen özellik); SST bu duyarlılığı gidermek için geliştirilmiştir.

## 5. SST k-ω (SST-2003, NASA TMR "SST-2003" sürümü)

    k:  ∇·(ρuk) = ∇·[(μ + σ_k μ_t)∇k] + P̃_k − β* ρ ω k,             P̃_k = min(P_k, 10 β* ρ k ω)
    ω:  ∇·(ρuω) = ∇·[(μ + σ_ω μ_t)∇ω] + γ ρ S² − β ρ ω² + 2(1−F₁) ρ σ_ω2 (1/ω) ∇k·∇ω
    μ_t = ρ a₁ k / max(a₁ ω, S F₂),  a₁ = 0.31

    F₁ = tanh(arg₁⁴),  arg₁ = min[ max(√k/(β* ω d), 500ν/(d² ω)), 4ρσ_ω2 k/(CD_kω d²) ]
    CD_kω = max(2ρσ_ω2 (1/ω) ∇k·∇ω, 10⁻¹⁰)
    F₂ = tanh(arg₂²),  arg₂ = max(2√k/(β* ω d), 500ν/(d² ω))
    Katsayılar φ = F₁φ₁ + (1−F₁)φ₂:
      σ_k1 = 0.85, σ_ω1 = 0.5, β₁ = 0.075, γ₁ = 5/9;  σ_k2 = 1.0, σ_ω2 = 0.856, β₂ = 0.0828, γ₂ = 0.44; β* = 0.09

ω denkleminin üretimi sınırlanmamış γρS²'dir (sınırlayıcı yalnız k denkleminde). Duvar koşulları Wilcox ile aynı.

## 6. Sayısal uygulama (tüm skaler denklemler ortak)
- Sonlu hacim, ayrık (segregated): her SIMPLE iterasyonunda momentum + basınç düzeltmesinden sonra türbülans denklemleri sırayla çözülür
  (k, sonra ε/ω; μ_t sonra güncellenir).
- Konveksiyon: First Order Upwind (varsayılan) veya Second Order Upwind (sınırlı doğrusal yeniden yapılandırma, Venkatakrishnan; ertelenmiş düzeltme).
- Difüzyon: ortogonal kısım kapalı (implicit), ortogonal-olmayan düzeltme açık ve **ortogonal akının yarısıyla sınırlı** (OpenFOAM "limited 0.5").
  Bu sınırlama ω için zorunludur: ω duvardan ilk hücreye ~10⁸ kat değişir; eğri/çarpık duvar hücrelerinde (firar kenarı, C-grid) sınırsız düzeltme
  sahte kaynak/kuyu üretip ω'yı sıfıra indiriyor ve μ_t'yi 10¹⁰'a çıkarıyordu (v0.6 geliştirmesi sırasında bulunan hata; test:
  `tests/test_turbulence_2eq.py::test_omega_stays_positive_at_the_trailing_edge`).
- Kaynak: pozitif kısım açık (S_u), negatif kısım kapalı (S_p φ). Toplam açık kısım negatif kalırsa köşegene taşınır (Patankar); yakınsamada
  denklem değişmez, ara iterasyonlarda negatif değer oluşmaz. Son güvenlik: taban değer (k ≥ 10⁻¹⁴ U², ω ≥ 10⁻¹⁴ U/L).
- Doğrusal sistem: BiCGStab, iki-denklem modellerinde göreli tolerans 10⁻⁹ (k ve ε onlarca mertebeye yayıldığı için gevşek tolerans serbest
  akımda gürültü üretiyordu).
- Alt-gevşetme (under-relaxation): k, ε/ω denklemleri α_k, α_ε (varsayılan 0.8); türbülans viskozitesi μ_t ← α_μt μ_t,yeni + (1−α_μt) μ_t,eski
  (varsayılan 0.6; RNG/realizable'da tam yakınsama için gerekli).
- Giriş/farfield değerleri: Fluent'in yöntemleri (`cfd/physics/turbulence_bc.py`):
  - *Intensity and Viscosity Ratio:* k = 1.5 (U I)², ε = ρ C_μ k²/μ_t, ω = ρ k/μ_t, μ_t = (μ_t/μ)·μ (varsayılan I = %5, μ_t/μ = 10)
  - *Intensity and Length Scale:* ε = C_μ^{3/4} k^{3/2}/l, ω = √k /(C_μ^{1/4} l)
  - SA: ν̃ = χ ν, χ⁴/(χ³ + c_v1³) = μ_t/μ (Newton), ya da doğrudan ν̃.
  Çıkış yüzlerinde geri akış (backflow) olursa aynı değerler kullanılır.
