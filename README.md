# CFD Platform v0.6.9

Windows için modüler, doğrulanabilir bir CFD platformu: mevcut mesh'i (Pointwise, Gmsh, CGNS…) içe aktarır, gerçek bir sonlu hacim
çözücüsüyle (C++ çekirdek, OpenMP) çözer, yakınsamayı izler ve mühendislik çıktıları üretir.  
Sağ üst köşe markası: **EBUBEKİR KARAMANOĞLU**.

## Hızlı başlangıç (Windows)
1. **Arşivi önce bir klasöre çıkarın**, sonra `Baslat.bat`'a çift tıklayın (ilk açılışta kurulumu kendisi yapar) → arayüz. Örnek: **File > Open case…** → `examples/naca0012_sa_re1e6.cfdcase.json` → **Solver > Çalıştır**.
2. Testler: `test.bat`; doğrulama raporu: `validate.bat` (`docs/VALIDATION_RESULTS.md`).
3. Arayüzsüz büyük mesh: `run_solver.bat case.cfdcase.json cikti_klasoru`.

C++ çözücü `bin\cfdsolve.exe` hazır gelir (MinGW-w64 ile derlendi, statik). Yeniden derlemek için `cpp/README.md`.

## v0.6.9
- Devam (restart) sonrası continuity residual'ı 1'e sıçramıyor: normalizasyon değeri restart dosyasında saklanıyor (yalnız bu sürümle kaydedilen çözümler için).

## v0.6.8
- Sonuçlar sekmesinde yakınlaştırdıktan sonra araç çubuğundaki geri / ileri / ev düğmeleri çalışıyor.
- Sağ üstte uygulama adı "KARAMANOĞLU HAD"; sol altta "Bu uygulama EBUBEKİR KARAMANOĞLU tarafından geliştirilmiştir."

## v0.6.7
- **File > Save project / Open project:** ayarlar + mesh + çözüm (restart dahil) tek `.cfdproj` dosyasında.
- **Durdur → Devam** artık çözümü kaldığı yerden sürdürüyor; Durdur sonrası **Çalıştır**'a basınca "analiz sıfırdan başlar" uyarısı ve
  "Kaldığı yerden devam et" seçeneği çıkıyor.
- Solver / Initialization sekmesindeki ayarlar da case'e ve projeye kaydediliyor.

## v0.6.6
- **File > Save solution…**: mevcut çözüm klasörünü (result.npz, alanlar, yüzey verisi, restart, log) seçtiğiniz klasöre kopyalar.

## v0.6.5
- **Save case çözümü de kaydediyor:** çözüm dosyaları case dosyasının yanına `<ad>_cozum` klasörüne kopyalanır; **Open case** ile açınca çözüm de otomatik yüklenir.
- **File > Load solution (result.npz)**: eski çalışmaları (`%USERPROFILE%\.cfdplatform\runs\...`) açmak için.
- Kapatırken / başka case açarken kaydedilmemiş çözüm veya değişiklik varsa uygulama sorar (Kaydet / Kaydetme / İptal); çözücü çalışıyorsa uyarır.

## v0.6.4
- Sonuçlar sekmesinde araç çubuğuyla yakınlaştırınca / kaydırınca görüntü yeni alan için yeniden hesaplanıyor (eskiden önceki görüntü büyütülüyor, duvar kenarında basamaklar görünüyordu).

## v0.6.3
- Initialize yapılmadan Çalıştır'a basılırsa çözüm artık seçili giriş/farfield sınırından otomatik başlatılıyor (log'a yazılır). Eskiden sıfır hızdan başlıyor ve 1. iterasyonda ıraksıyordu.

## v0.6.2
- Dış sınırdaki (alanın kenarındaki) "Wall" adlı sınırlar artık otomatik no-slip wall önerilmiyor, symmetry öneriliyor (Pointwise varsayılan adı; ıraksamaya yol açıyordu).

## v0.6.1
- **Akış görüntüleme** (Sonuçlar sekmesi): Contours, Streamlines, Pathlines, Velocity Vectors; Static / Dynamic / Total Pressure, Cp,
  Velocity, Vorticity ve türbülans alanları. TURBO renk haritası, düğüm değerleriyle yumuşak geçiş, isteğe bağlı seviyeli kontur.
- **Kuvvet katsayısı yakınsama kriteri:** CL ve CD sabitlenmeden çözüm durmaz (residual'lar hedefe inse bile).
- `Baslat.bat`: tek tıkla kurulum + çalıştırma; hata olursa pencere açık kalır ve hata `logs\son_hata.txt`'ye yazılır.
- Iraksama mesajı güncellendi (mesh birimi, sınır koşulları).

## v0.6.0'da neler vardı
- **Yeni türbülans modelleri** (C++ çekirdek, duvar çözünürlüklü): **Realizable k-ε** (Shih ve diğ. 1995), Standard ve RNG k-ε
  (üçü de Enhanced Wall Treatment ile), **Wilcox k-ω** (1988) ve **SST k-ω** (SST-2003). Denklemler ve kaynaklar: `docs/TURBULENCE.md`.
  Doğrulama: NASA TMR düz levha (her model, Cf ve CD ±%5) ve NACA 0012 Re = 6×10⁶ (`docs/VALIDATION.md`).
- **Fluent tarzı arayüz:** Solution Methods (SIMPLE/SIMPLEC, First / Second Order Upwind - momentum ve türbülans ayrı), Solution Controls
  (Under-Relaxation Factors, açıklamalı), Standard Initialization (Compute from), Run Calculation. BC diyalogları Fluent adlarıyla:
  Velocity Specification Method, Gauge Pressure, Turbulence Specification Method (Intensity and Viscosity Ratio / Length Scale / ν̃).
- **Kuvvet grafiği:** CL/CD/CM her iterasyonda; eksenler ilk geçiş iterasyonlarına göre değil, yakınsayan kısma göre ölçeklenir; ıraksama uyarısı.
- **Iraksama tespiti:** hız serbest akımın 1000 katını aşarsa çözücü durur ve ne yapılacağını yazar (çözücü süreci artık "beklenmedik şekilde" bitmiyor).
- Hata düzeltmesi: ω denkleminde (eğri/çarpık duvar hücreleri) ortogonal-olmayan difüzyon düzeltmesinin ω'yı sıfıra itmesi.

## v0.5.0'da neler vardı
- **Spalart-Allmaras türbülans modeli** (SA-noft2, NASA TMR sürümü), C++ çekirdekte; kesin **duvar mesafesi** (k-d ağacı).
  Doğrulama: NASA TMR düz levha (Cf, CD; 3 ağ) ve NACA 0012 Re = 6×10⁶, α = 0°/10° (`docs/VALIDATION_RESULTS.md`).
- **Farfield** sınır koşulu (sıkıştırılamaz; u∞·n işaretine göre giriş/çıkış), SA giriş değeri ν̃/ν.
- **Kuvvetler:** CL, CD, CM (basınç ve viskoz kısımlar ayrı), canlı katsayı geçmişi; **Cp, Cf, y+** dağılımları (y+ çözülmüş duvar kayma gerilmesinden).
- **Referans değerleri** (Monitors sekmesi): chord, alan, U∞, hücum açısı, ρ, moment noktası otomatik bulunur ve düzenlenebilir; Re ve Mach gösterilir.
- **Mesh ölçeği:** chord = 1 normalize Pointwise mesh'leri gerçek boyuta ölçekleme (dosya değişmez).
- **limited_linear_upwind** (Venkatakrishnan sınırlayıcı): yüksek en-boy oranlı airfoil ağlarında kararlı ikinci mertebe konveksiyon.
- **C-grid üretici** (airfoil, iz kesiği), kalite kontrolünde ek ölçüt (face skewness).
- Hata düzeltmeleri: Reynolds ön-kontrolünün dış domain'i (ör. 28 m) referans uzunluğu sanması; çıkış yüzü başlangıç akısının 0 olması
  (yüksek Re'de ıraksama); NumPy 2 sayı biçiminin C++'a bozuk başlangıç değeri göndermesi; VTU dosyasının meshio ile okunamaması.

## Gerçek durum (özet)
Çalışan: 2B/3B kararlı sıkıştırılamaz akış; laminar, Spalart-Allmaras, k-ε (Standard/RNG/Realizable), k-ω (Wilcox/SST) - 2B doğrulandı, 3B deneysel.  
Henüz yok: Transition SST, RSM, LES/DES (geçici çözücü gerekir), enerji denklemi, sıkıştırılabilir çözücü, MPI. Tam tablo: `docs/SUPPORT_MATRIX.md`, plan: `docs/ROADMAP.md`.

## Dokümanlar
`docs/USER_GUIDE.md` (kullanım, kanat analizi adım adım, Reynolds açıklaması) · `docs/TECHNICAL.md` (denklemler, ayrıklaştırma, dosya biçimleri) · `docs/TURBULENCE.md` (türbülans modelleri) ·
`docs/VALIDATION.md` / `docs/VALIDATION_RESULTS.md` · `docs/SUPPORT_MATRIX.md` · `docs/THIRD_PARTY.md` · `LICENSE`.
