# Teknik dokümantasyon (v0.6.0)

Mimari: `cfd/core` (case, birim, kaynak, log) | `cfd/mesh` (model, io, topology, geometry, quality, generate) |
`cfd/physics` (malzeme, y+, yetenek matrisi) | `cfd/viz` (PyVista dönüşümü) | `cfd/app` (PySide6 GUI) |
`cfd/solver` (incompressible.py: çözücü, run.py: ayrı süreç, linsolve.py), `cfd/post` (örnekleme), `cfd/validation` (benchmark, hata ölçütleri, Ghia verisi).

Veri modeli: SI birimleri; noktalar (N,3) float64; hücreler aynı tipli ardışık bloklar (dosya sırası korunur);
Gmsh düğüm sırası iç standarttır (prism için SU2/VTK ile dönüşüm okuyucu/yazıcıda yapılır, hizalama test edilmiş değil
ama kalite modülü yönelimden bağımsızdır). Topoloji: owner/neighbour yüz listesi; geometri: yüz alan vektörleri owner->neighbour,
hücre hacmi piramit ayrıştırması (3B) / Shoelace (2B).

Kalite metrik tanımları: `cfd/mesh/quality.py` başlık docstring'i. Skewness tanımı 1'i aşabilir (merkezlerin yüz düzlemiyle
kesişimi uzak ise); bu çok yüksek non-orthogonality ile birlikte görülür.

Kaynaklar: Moukalled, Mangani, Darwish - *The Finite Volume Method in CFD* (geometri/skewness/non-orthogonality kavramları);
White - *Viscous Fluid Flow* (Sutherland); Schlichting - *Boundary-Layer Theory* (düz levha sürtünme korelasyonu);
CGNS SIDS/HDF5 mapping dokümantasyonu; SU2 mesh format dokümantasyonu.

## Çözücü (cfd/solver/incompressible.py)
Denklemler: div(ρu)=0, div(ρuu) = -∇p + div(μ∇u) (kararlı, sabit ρ, μ, birim derinlik). Hücre merkezli, yüz tabanlı FVM (üçgen/dörtgen).
- Konveksiyon: ρ F φ_f, upwind implisit; linear_upwind / central ertelenmiş düzeltme (Green-Gauss gradyanları).
- Difüzyon: aşırı-gevşetilmiş ortogonal kısım implisit (Γ=|S|²/(S·d)), non-orthogonal kısım (T = S - Γd) açık düzeltme.
- Basınç-hız: SIMPLE (D=V/aP, α_p≈0.3) veya SIMPLEC (D=V/(aP-Σ|anb|), α_p≈0.9). Rhie-Chow yüz akısı
  F = ρ[ū_f·S - D̄(Γ(p_N-p_P) - (∇p)_f·S)] + (1-α_u)(F_eski - ρū_f,eski·S) (Majumdar).
- Basınç düzeltme denklemi: Σ ρD̄Γ(p'_P - p'_N) = -Σ F*; çıkış yüzlerinde p'=0, çıkış yoksa bir hücre sabitlenir.
- Lineer çözücü: SciPy splu (≤60k hücre) veya ILU-önkoşullu CG/BiCGStab.
- Süreç mimarisi: `python -m cfd.solver.run` stdout'a `@ITER/@INFO/@DONE/@ERROR` satırları (JSON) yazar, stdin'den pause/resume/stop alır.
  GUI QProcess ile okur ve 100 ms'lik zamanlayıcıyla toplu işler; her iterasyon tabloya yazılır, grafik toplu çizilir.
Kaynaklar: Ferziger & Perić (Computational Methods for Fluid Dynamics, böl. 8); Moukalled, Mangani, Darwish (böl. 15);
Majumdar (1988) Rhie-Chow; Ghia vd. (1982); Roache (1994) GCI.

## C++ çekirdek (cpp/)
- **Kontrol kanalı:** durdur/duraklat/devam, `--control` dosyasındaki (run|pause|stop) kelimeyle yapılır, iterasyonlar arasında yoklanır. stdin kullanılmaz
  (Windows'ta stdin okuyan arka plan iş parçacığı çözücü sürecinin başlangıcını kilitliyordu: `Duraklat->Devam` ile açılma belirtisi). Üst süreç `--parent-pid` ile izlenir.
- **Doğrudan SU2 modu** (`--su2 mesh --case case.txt`): `src/su2mesh.hpp` dosyayı belleğe alır, satır satır ayrıştırır, yüz anahtarlarını (sıralı düğüm dörtlüleri) sıralayıp
  tekilleştirir (owner = küçük hücre numarası), yüz/hücre geometrisini Python koduyla aynı formüllerle hesaplar (2B Shoelace, 3B üçgen-yelpaze + piramit ayrıştırma),
  marker yüzlerini yüzlere eşler (eşleşmeyen/iç yüz/açık sınır -> açık hata). `src/vtu.hpp` ham-appended ikili VTU yazar (SU2 ve VTK hücre tipi/sırası aynıdır).
- Veri: `mesh.bin` (owner/neighbour, yüz merkezleri, alan vektörleri, hücre merkezleri/hacimleri; Python topoloji+geometri koduyla üretilir) + `case.txt`.
- Yapı: hücre->yüz CSR (gather tarzı döngüler: OpenMP'de yarış yok), tek seyrek desen (diyagonal önde) momentum ve basınç matrisleri için.
- Lineer çözücüler: momentum için Jacobi önkoşullu BiCGStab (relTol 1e-3, başlangıç residual'ına göreli); basınç için PCG + agregasyon AMG
  (iki geçişli ikili eşleştirme, Galerkin kaba operatör, Jacobi yumuşatıcı, kaba seviye yoğun Cholesky, aşırı-düzeltme 1.8).
  AMG hiyerarşisinin yapısı bir kez kurulur, SIMPLE iterasyonlarında yalnız değerler yenilenir.
- Python algoritmasıyla aynı: residual tanımları, Rhie-Chow (Majumdar), skewness düzeltmeli Green-Gauss, SIMPLEC (Rhie-Chow'da V/aP, basınç düzeltmesinde V/(aP-Σ|anb|)).
- Süreç: `@INFO/@ITER/@DONE/@ERROR`; durdurma `_Exit` ile (stdin dinleyici iş parçacığı stdio kilidini tutarken exit() kilitlenir).
- Bellek ölçümü: Linux `VmHWM` (ru_maxrss fork/exec'te ebeveynin tepesini taşır).

Yol haritası: bkz. docs/ROADMAP.md. (Eski not: Aşama 3 = Spalart-Allmaras ve non-orthogonal ağlarda doğrulama; Aşama 4 = sıkıştırılabilir çözücü ... (docs/SUPPORT_MATRIX.md)

## v0.6.0: iki-denklem türbülans modelleri
Denklemler, sabitler, duvar yakını işlemi ve sayısal uygulama: **docs/TURBULENCE.md**. Kod: `cpp/src/turbulence_impl.inc`
(SA dahil tüm türbülans denklemleri için ortak skaler taşınım çözücüsü `assemble_solve_scalar`).
Sayısal kararlılık için eklenenler (hepsi yakınsamış çözümü değiştirmez):
- sınırlı (bounded) konveksiyon: a_P = Σ a_N, kütle akıları henüz korunumlu değilken de M-matris;
- ortogonal-olmayan difüzyon düzeltmesi ortogonal akının yarısıyla sınırlı;
- negatif açık kaynak köşegene (Patankar);
- k, ε, ω sistemleri |φ_eski| ile ölçeklenerek çözülür (göreli tolerans her hücrede anlamlı);
- üretim sınırlayıcı P_k ≤ 10 ρ ε (k-ε) / 10 β* ρ k ω (k-ω);
- μ_t alt-gevşetmesi (α_μt, varsayılan 0.6). Restart dosyası artık μ_t'yi de içerir (restart = kesintisiz çalışma, bit düzeyinde).
Iraksama tespiti: |u| > 1000 U_ref olursa çözücü durur; mesaj hücre konumunu ve oradaki μ_t/μ'yü verir.

## v0.5.0: Spalart-Allmaras ve kanat son-işlemi

### Spalart-Allmaras (cpp/src/incompressible.hpp: `sa_step`, `update_mut`)
Sürüm: standart SA, **ft2 terimi olmadan** ("SA-noft2", NASA Turbulence Modeling Resource adlandırması; TMR doğrulama vakalarının kullandığı sürüm),
TMR not 1(c)'deki S̃ sınırlayıcısı ile. Sıkıştırılamaz, ρ ile çarpılmış korunum formu:

    div(F ν̃) − ν̃ div(F) = div( (μ + ρν̃)/σ ∇ν̃ ) + ρ c_b2/σ |∇ν̃|² + ρ c_b1 S̃ ν̃ − ρ c_w1 f_w (ν̃/d)²
    χ = ν̃/ν,  f_v1 = χ³/(χ³ + c_v1³),  f_v2 = 1 − χ/(1 + χ f_v1),  μ_t = ρ ν̃ f_v1
    S̄ = ν̃ f_v2/(κ² d²);  S̃ = Ω + S̄ (S̄ ≥ −c_v2 Ω),  aksi halde S̃ = Ω + Ω(c_v2² Ω + c_v3 S̄)/((c_v3 − 2c_v2)Ω − S̄)
    r = min(ν̃/(S̃ κ² d²), 10),  g = r + c_w2 (r⁶ − r),  f_w = g [(1 + c_w3⁶)/(g⁶ + c_w3⁶)]^(1/6)
    c_b1 = 0.1355, c_b2 = 0.622, σ = 2/3, κ = 0.41, c_w1 = c_b1/κ² + (1 + c_b2)/σ, c_w2 = 0.3, c_w3 = 2, c_v1 = 7.1, c_v2 = 0.7, c_v3 = 0.9
Ω = |∇×u| (2B: |∂v/∂x − ∂u/∂y|), Green-Gauss gradyanlarından (güncellenmiş hız alanı).
Ayrıklaştırma: birinci mertebe upwind konveksiyon (implisit), merkezi difüzyon + açık non-orthogonal düzeltme, üretim ve c_b2 terimi açık (her zaman ≥ 0),
yok etme implisit (köşegene ρ c_w1 f_w ν̃/d² V). Under-relaxation α_ν̃ (varsayılan 0.8); çözümden sonra ν̃ ≥ 0 uygulanır.
Sıralama (ayrık/segregated): momentum → basınç düzeltmesi → hız düzeltmesi → ν̃ → μ_t. Momentumda μ_eff = μ + μ_t (yüzde doğrusal enterpolasyon) ve
türbülans gerilmesinin açık kısmı div(μ_t (∇u)^T) eklenir (laminar akışta μ sabit olduğundan bu terim süreklilik gereği sıfırdır, eklenmez).
Sınır koşulları: duvarda ν̃ = 0 (μ_t = 0); giriş/farfield girişinde ν̃ = (ν̃/ν)·ν (patch parametresi `nutilda_ratio`, varsayılan 3);
çıkışta sıfır gradyan, geri akışta giriş değeri; simetride akı yok.
Residual: Σ|b − Aν̃| / (Σ|a_P| · ν̃_ref), ν̃_ref = max(ν̃_alan, ν̃_giriş, ν).
Sınırlama: duvar fonksiyonu yok (y+ ≈ 1 gerekir); ft2/geçiş yok; sıkıştırılabilir SA yok; SA yalnız C++ motorunda (NumPy motoru laminer).
Kaynaklar: Spalart & Allmaras (1994) La Recherche Aérospatiale 1:5-21; NASA TMR "The Spalart-Allmaras Turbulence Model" sayfası (sürümler, not 1(c)).

### Duvar mesafesi (cpp/src/walldist.hpp)
No-slip duvar yüzlerinin merkezleri üzerinde k-d ağacı. Her hücre merkezi için en yakın merkezin yüzüne kesin mesafe d0 bulunur; sonra
|q − c_i| ≤ d0 + R_max olan tüm yüzler (R_i: yüzün merkezden en uzak noktası) kesin olarak test edilir → sonuç yüz kümesi üzerinde **kesin minimumdur**
(yaklaşık "en yakın merkez" değil). 2B'de yüz, merkezden ± |S|/2 uzanan doğru parçasıdır (kesin). 3B'de yüz düzlemi + eşdeğer disk (yarıçap √(|S|/π)):
dik izdüşüm diskin içindeyse (tüm duvar yakını hücreler) kesin dik mesafe, değilse hata yüz boyutuyla sınırlı. Test: O-grid'de çokgen duvara kesin mesafe, 1e-12.

### Farfield BC (sıkıştırılamaz)
Parametreler: `velocity_magnitude`, `aoa` (rad, x-y düzleminde), isteğe bağlı `static_pressure_abs` (varsayılan operating basınç), `nutilda_ratio`.
Çözüm başında her yüz u∞·S işaretine göre sabit sınıflandırılır: u∞·S < 0 → hız girişi (u = u∞), aksi halde basınç çıkışı (p = p∞, sıfır gradyan hız).
Sınıflandırma çözüm boyunca değişmez (salınım yok). Python ve C++ motorunda aynı kural.

### Sınırlı linear-upwind (limited_linear_upwind)
φ_f = φ_U + ψ_U ∇φ_U·(x_f − x_U), ψ: Venkatakrishnan (1995) hücre sınırlayıcısı, hücre ve yüz komşularının (sınır değerleri dahil) min/max'ına göre.
ε² = (K (max φ − min φ))², K = 0.05 ("Venkatakrishnan-Wang" ölçeklemesi): hücre boyutundan bağımsız, böylece ince sınır tabakası hücreleri düzgün
bölgelerde sınırlanmaz. (Hacme dayalı ε, NACA 0012 ağında neredeyse her yerde sınırlayıp çözümü birinci mertebeye düşürüyordu.)
Sınırlayıcısız `linear_upwind`, en-boy oranı ~10⁴ olan airfoil ağlarında ilk iterasyonlarda ıraksadı; sınırlı sürüm kararlı. Python ve C++'ta aynı tanım.

### Kuvvetler ve yüzey büyüklükleri
Duvar yüzü basıncı p_w = p_P + ∇p_P·(x_f − x_P) (gauge); duvar kayma gerilmesi τ_w = μ (u_P − u_w)_t / d_n, d_n = (x_f − x_P)·n (duvarda μ_t = 0).
Cisme etkiyen kuvvet F = Σ p_w S + Σ τ_w |S| (S akışkandan dışarı = cismin içine). CL = F·e_lift/(qA), CD = F·e_drag/(qA), q = ½ρU²;
e_drag serbest akım yönünde, e_lift ona dik (saat yönü tersine); CM = Σ (x − x_ref)×dF · e_axis /(qAL), e_axis = −z (2B'de burun-yukarı pozitif).
C++ her N iterasyonda katsayıları hesaplar (@ITER "coefficients"), sonda `surface.csv` yazar; Python aynı integrali bağımsız yapar
(`cfd/post/surface.py`, `forces.json`) - iki sonuç testte 1e-9 ile aynı. y+ = ρ u_τ d_n/μ, u_τ = √(|τ_w|/ρ): korelasyon değil, çözümden.

### Referans değerleri ve "28 m" hatası (cfd/physics/reference.py)
v0.4'te ön-kontrol Reynolds sayısını, BC tipi "wall" ile *başlayan* tüm patch'lerin sınır kutusundan hesaplıyordu; dış sınıra konan `wall_slip`
de dahil oluyor ve C-grid'de domain boyutu (ör. 28 m) chord yerine kullanılıyordu. Yeni kurallar: yalnız `wall_noslip`/`wall_moving` cisimdir;
2B referans uzunluğu cisim noktalarının **kesin çapı** (konveks örtü üzerinde; airfoil'de LE→TE = chord); A = L×1 m; U∞ ve açı farfield/velocity_inlet
BC'sinden (iç akışta hareketli duvar hızından); moment noktası c/4. Tümü Monitors sekmesinde gösterilir ve düzenlenebilir.

### Mesh ölçeği
`case.mesh.scale` (varsayılan 1): koordinatlar okunduktan sonra bu faktörle çarpılır (C++ .su2 mesh okuyucusunda `scale` anahtarı, Python yolunda
okumadan hemen sonra). Dosya hiç değişmez. Test: doğrudan .su2 okuma + scale = önceden ölçeklenmiş mesh (hücre merkezleri 1e-14, alanlar 1e-9).

### Dosya biçimleri (C++ → Python)
`fields.bin`: int32 C, nd; nd hız bileşeni + p (C×float64); ek blok: int32 n, her alan için 32 bayt ad + C×float64 (`nuTilde`, `mu_t`, `wall_distance`).
v0.4 okuyucuları ek bloktan önce durur. `cpp_restart.bin`: başlık h[4] = 1 ise sonda ν̃ vardır (laminar restart'tan SA'ya geçişte ν̃ serbest akım değerinde kalır).
`result.vtu`: v0.5'ten itibaren satır içi base64 DataArray (UInt64 başlık); v0.4'ün ham appended biçimi meshio'nun okuyucusunda bazı dizi boylarında bozuluyordu.

### v0.5'te düzeltilen hatalar
1. **Çıkış yüzü başlangıç kütle akısı 0'dı** (Python ve C++): düzgün akış bile ilk basınç düzeltmesinde çıkış hücrelerine büyük kütle dengesizliği
   enjekte ediyor, yüksek Re'de ıraksıyordu. Artık çıkış akısı başlangıç alanından (sıfır gradyan) hesaplanır. Regresyon testi var.
2. **NumPy 2 sayı biçimi:** `repr(np.float64(x))` = `np.float64(x)` metnini C++ ayrıştırıcı okuyamıyor, başlangıç hızı sessizce bozuluyordu.
   Case yazıcı artık her sayıyı açıkça float/int'e çevirir; C++ ayrıştırıcı okunamayan değerde açık hata verir.
3. Reynolds/referans uzunluğu hatası (yukarıda).
4. Kalite kontrolünde çarpıklık (skewness) artık **engelleyici değil** (uyarı): yüksek en-boy oranlı sınır tabakası/iz hücrelerinde iki çarpıklık ölçüsü de
   büyür ama hücreler geçerlidir. Engelleyici hatalar: ters/sıfır hacimli hücre, Sf·d ≤ 0 (çözücü reddeder), >%1 hücrede non-orthogonality > 88°.

### C-grid üretimi (cfd/mesh/generate/structured.py: `airfoil_cgrid`, `naca4_cgrid`)
İç ızgara çizgisi: alt iz (çıkış → TE) + airfoil (TE → alt yüzey → LE → üst yüzey → TE) + üst iz; iz kesiği düğümleri paylaşılır (konformal).
Duvar-normal çizgiler (düzleştirilmiş normaller; TE'ye yakın son `te_blend` chord'da düşeye dönen) `blend_distance` sonrasında dış C sınırına
(TE merkezli yarıçap R yarım çember + y = ±R doğruları) uzanan doğrulara karışır. Tüm çizgiler için ortak bir duvar-normal dağılımı (ilk yükseklik h1)
kullanılır; izde ilk katmanlar en az yerel iz yüksekliğinde düzgündür (h1(1 + ξ²/(1+ξ)), ξ = dx/0.02, en fazla `wake_first_max`).
LE ve TE kümelenmesi ayrı ayarlanır (`clustering`, `te_clustering`). NACA 0012 (129+2×48)×96 ağında ters hücre yok, ortalama non-orthogonality ≈ 6°.
Bilinen sınırlama: cebirsel (eliptik düzgünleştirme yok); duvar hücrelerinde LE ve TE'de non-orthogonality yüksek (TE'de yarım kama açısı kadar).
