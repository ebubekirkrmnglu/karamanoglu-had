# Yol haritası - hedef: tüm hız ve Reynolds aralığında airfoil analizi

Hedef (kullanıcı kararı): ANSYS Fluent / OpenFOAM sınıfında, düşük/yüksek Re ve Mach, RANS (SA, k-ε, SST) ve sonra LES, ~6 milyon hücre / 16 GB RAM.
Her adım ancak doğrulama testleriyle birlikte "tamam" sayılır. Süre tahmini vermiyorum: bunlar büyük işlerdir.

## Şu an (v0.6.0)
- **k-ε (Standard, RNG, Realizable; Enhanced Wall Treatment), Wilcox k-ω, SST k-ω (2003)** - 2B doğrulandı (TMR düz levha her model,
  NACA 0012), 3B deneysel. Fluent terimleriyle arayüz (Solution Methods / Controls / Initialization, BC Turbulence Specification Method).

## v0.5.0
- **Spalart-Allmaras** (2B doğrulandı: NASA TMR düz levha, NACA 0012 Re=6M α=0°/10°; 3B deneysel), kesin duvar mesafesi, farfield BC,
  Venkatakrishnan sınırlı linear-upwind, kuvvet/moment (basınç+viskoz), Cp/Cf/y+, referans değerleri, mesh ölçeği, C-grid üretici.
- Düzeltilen hatalar: çıkış başlangıç akısı, NumPy-2 sayı biçimi, Reynolds referans uzunluğu (28 m), engelleyici çarpıklık ölçütü.

## v0.4.0
- C++ çekirdek (OpenMP): kararlı, sıkıştırılamaz, laminar, SIMPLE/SIMPLEC, 2B (doğrulandı) ve 3B (deneysel).
- **C++ mesh ön-işleme (.su2 ASCII mesh dosyası):** okuma + topoloji + geometri + VTU çıktısı C++'ta; Python mesh'i hiç yüklemez. 1M hücre: okuma 0.4 s, topoloji+geometri 0.8 s, ön-işleme dahil tepe bellek 1.08 KB/hücre (2B).
- Python NumPy çözücüsü: C++ çekirdeğin referansı (aynı algoritma, sonuçlar 1e-9 içinde aynı).
- Arayüz, mesh okuma/kalite/üretim, case, süreç protokolü, Windows .exe (Wine'da test edildi).

## Sıra (öneri)
1. ~~C++ mesh ön-işleme~~ **TAMAM (.su2 mesh dosyası için).** Kalan: CGNS/Gmsh/OpenFOAM okuyucuları C++'ta (şu an bu formatlar Python yolundan geçer, ~0.9 KB/hücre ek bellek), arayüzün çok büyük mesh'i göstermesi (arayüz mesh'i hâlâ Python'da yükler; büyük mesh için `run_solver.bat`).
2. ~~Duvar mesafesi + Spalart-Allmaras (sıkıştırılamaz) ve son-işlem~~ **TAMAM (v0.5).** Kalan: α=15° ve ağ-bağımsızlık (GCI) çalışması NACA 0012'de,
   SA-neg, ft2/geçiş (SA-BCM veya γ-Reθ), yakınsama hızlandırma (SIMPLE iterasyon sayısı büyük ağlarda yüksek: implisit pseudo-transient / coupled çözücü).
3. ~~SST k-ω ve k-ε ailesi~~ **TAMAM (v0.6, duvar çözünürlüklü).** Kalan: duvar fonksiyonları (y+ 30-300 ağlar için, Standard/Scalable), Transition SST (γ-Reθ), SST eğrilik düzeltmesi, Reynolds Stress Model.
4. **Yoğunluk tabanlı sıkıştırılabilir çözücü** (Roe/AUSM+, limiter'lı MUSCL, implicit; SA ile): transonik/süpersonik airfoil
   (NACA 0012 M=0.8, RAE 2822), şok yakalama doğrulaması. Düşük Mach için ön koşullandırma gerekir.
5. **MPI** (METIS bölütleme) ve daha güçlü AMG (yumuşatılmış agregasyon veya AMGCL/hypre entegrasyonu): çok düğümlü ve >6M hücre.
6. **Geçici akış** (PISO/ikinci mertebe zaman), **LES/DES**, geçiş modelleri, bluff body vakaları.

## Bilinen darboğazlar / riskler
- 16 GB RAM'de pratik sınır: çözücü ~1.0-1.4 KB/hücre ölçüldü (laminar). Türbülans denklemleri ekledikçe artar (varsayım: ~80 B/hücre/denklem).
  Sıkıştırılabilir yoğunluk-tabanlı çözücü (blok matrisler) hücre başına çok daha fazla bellek ister.
- Lineer çözücü: agregasyon-AMG (düz agregasyon, Jacobi yumuşatıcı) 1M hücrelik Poisson'da 19 PCG iterasyonu ile çözdü; çok yüksek en-boy oranlı
  sınır tabakası ağlarında performansı **ölçülmedi**.
- Performans (çok çekirdekli ölçeklenme, 24 çekirdek) bu geliştirme ortamında ölçülemedi (1 çekirdek); kullanıcı makinesinde ölçülmeli.
