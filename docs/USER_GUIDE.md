# Kullanıcı kılavuzu (v0.6.7)

1. Arşivi bir klasöre çıkarın ve `Baslat.bat`'a çift tıklayın: ilk açılışta Python sanal ortamını kurar (internet gerekir), sonra uygulamayı açar. Python 3.10-3.13 (3.12 önerilir). Hata olursa pencere açık kalır ve hata metni `logs\son_hata.txt`'ye yazılır.
2. **File > Open mesh…** ile `.su2/.msh/.vtu/.cgns` açın, ya da **Mesh > Generate…** ile H-grid / NACA O-grid üretin.
3. **Mesh** sekmesi: bilgi, kalite raporu (bölge bazlı), renklendirme (skewness, non-orthogonality…), düğüm/kenar gösterimi,
   renk aralığı, "Patch'e yakınlaş" (ör. airfoil).
4. **Boundary Conditions**: her patch için BC tipi seçin (otomatik öneri sadece isimden tahmindir; siz onaylarsınız).
5. **File > Save case…** ile case kaydedin; mesh yolu, SHA-256, model ve BC'ler saklanır.
6. Alt panel: kaynaklar, çekirdek seçimi, bellek tahmini (kaba), log. Residual grafiği çözücü gelince dolacak.

Mesh dosyanız **asla değiştirilmez**; koordinatlar ve hücre sırası olduğu gibi kullanılır.
Örnekler: `examples/cavity_re100.cfdcase.json`, `examples/channel_re10.cfdcase.json`, `examples/naca0012_sa_re1e6.cfdcase.json` (Spalart-Allmaras).

## Analiz çalıştırma (2B, kararlı, sıkıştırılamaz)
1. Mesh'i açın (örnek: `examples/cavity_re100.cfdcase.json` için File > Open case). Kalite raporunda HATA olmamalı.
2. **Models**: Zaman=steady, Rejim=incompressible, Viscous = Laminar / Spalart-Allmaras / k-epsilon (3 tür) / k-omega (2 tür).
3. **Materials**: akışkanı seçin (sıkıştırılamaz çözücü yoğunluğu 288.15 K ve operating basınçta hesaplar).
4. **Boundary Conditions**: her patch için tip seçin, "Düzenle…" ile parametreleri girin (birim seçebilirsiniz; basınç için gauge/absolute seçilir).
   Hareketli duvar: wall_velocity_x/y. Çıkış: pressure_outlet (static_pressure_abs; gauge girerseniz operating basınç eklenir).
5. **Solver**: Solution Methods / Controls / Initialization / Run Calculation (aşağıdaki "Arayüzdeki terimler" bölümü).
6. **Çalıştır**. Sağ üstte **Iterations** sekmesi residual eğrilerini, alt panelde **Residual değerleri** her iterasyonu satır satır gösterir
   (yeşil = hedefin altı; hedefler tabloda düzenlenir; "CSV olarak kaydet" ile dışa aktarılır). Duraklat/Devam/Durdur düğmeleri çalışır.
7. Bitince **Mesh** sekmesinde "Renklendirme" kutusuna `solution: speed / u / v / p` eklenir.
Çıktılar `%USERPROFILE%\.cfdplatform\runs\<case>_<zaman>\` altında: `result.vtu` (ParaView), `result.npz`, `history.csv`, `restart.npz`, `run.cfdcase.json`.

## Kendi mesh'iniz (Pointwise)
.su2 mesh formatında dışa aktarın (2B, sınır isimleri Pointwise'taki BC isimleridir). Örnek: 600 bin hücreli 2B mesh okuma ve kalite analizi test edildi;
çözücü bu boyutta henüz denenmedi.

## Çözücü motoru ve çekirdek sayısı
- **Solver sekmesi > Çözücü motoru:** `auto` (C++ çekirdeği `bin\cfdsolve.exe` varsa onu kullanır), `cpp`, `python` (NumPy referans çözücüsü, yalnız 2B, çok yavaş).
- **Çekirdek sayısı:** alt panel > Kaynaklar. C++ motoru OpenMP ile bu kadar iş parçacığı kullanır (varsayılan: fiziksel çekirdek - 1).
- Bitince durum satırı motoru, iş parçacığı sayısını ve çözücünün tepe belleğini yazar.
- **Bellek:** ölçülen C++ çekirdek belleği ~1.0 KB/hücre (2B), ~1.4 KB/hücre (3B); Python ön-işleme ek ~0.9 KB/hücre (2B) / ~2.7 KB/hücre (3B).
  Mesh yüklenince arayüz bir tahmin ve uyarı gösterir. 6 milyon hücre hedefi için C++ mesh ön-işleme gerekir (docs/ROADMAP.md, adım 1).
- Restart: C++ motoru `cpp_restart.bin`, Python motoru `restart.npz` yazar; birbirine karıştırılamaz (açık hata verilir).
- 3B: yalnızca C++ motoru, deneysel. 3B mesh'te ön/arka düzlemler için `symmetry` kullanılabilir.

## Çok büyük mesh'ler (milyonlarca hücre)
- Mesh dosyası **.su2 (ASCII)** formatında olmalı: C++ çekirdek bu dosyayı doğrudan okur (Pointwise'ta bu formatta dışa aktarın). Python mesh'i yüklemez.
- Arayüz mesh'i hâlâ Python'da yükleyip çizer; milyonlarca hücrede bu yavaş ve bellek yoğundur. Bu durumda: case'i **küçük bir mesh ile** (aynı patch isimleri ve aynı sıra!)
  arayüzde hazırlayın, kaydedin, json içindeki `"mesh": {"path": ...}` alanını büyük `.su2` dosyasına çevirin ve `run_solver.bat case.json cikti` ile çalıştırın.
  Patch adı/sırası uyuşmazsa C++ çekirdek açık bir hata verir ("patch name mismatch").
- Ölçülen bellek (ön-işleme dahil): 2B ~1.1 KB/hücre, 3B ~1.5 KB/hücre -> 6 milyon 2B hücre ≈ 7 GB, 6 milyon 3B hücre ≈ 9 GB (extrapolasyon; 1M üstü ölçülmedi).
- Sonuç: `result.vtu` (ParaView), `result.npz`, `history.csv`, `cpp_restart.bin`.

## Arayüzdeki terimler (ANSYS Fluent ile aynı adlar) - v0.6
Arayüz Fluent'in adlarını kullanır; Fluent'te bir ayarı biliyorsanız burada aynı adla bulursunuz.

**Models > Viscous (türbülans modeli):** Laminar, Spalart-Allmaras (1 eqn), k-epsilon (Standard / RNG / Realizable), k-omega (Standard = Wilcox 1988,
SST). k-epsilon modellerinde **Near-Wall Treatment = Enhanced Wall Treatment** sabittir (duvar fonksiyonu yok, y+ ≈ 1 gerekir). Henüz olmayanlar
(Transition SST, Reynolds Stress, LES, DES, Energy) listede soluk görünür ve seçilemez. Denklemler: `docs/TURBULENCE.md`.
Kanat için öneri: **SST k-omega** veya **Spalart-Allmaras**; ayrılma/yüksek açıda Realizable k-ε de iyi bir karşılaştırma verir.

**Boundary Conditions:**
- *Velocity Inlet:* Velocity Specification Method (Magnitude and Direction / Components / Magnitude, Normal to Boundary), hız.
  Dış (farfield) sınırda "Normal to Boundary" kullanmayın: C-grid'in eğri sınırında akış her yüzde farklı yöne girer.
- *Pressure Outlet:* **Gauge Pressure** (operating basınca göre; dış akışta 0 Pa). Enerji denklemi kapalıyken **sıcaklık gerekmez**
  (yoğunluk ve viskozite malzemeden sabit alınır).
- *Pressure Far-Field:* hız büyüklüğü, hücum açısı (Angle of Attack), gauge basınç.
- *Turbulence* grubu (giriş, farfield ve çıkış için): giren akışın türbülans seviyesini tanımlar. Çıkışta yalnız **geri akış (backflow)**
  olursa kullanılır; normalde çıkış değerleri içeriden gelir. Yöntemler:
  - **Intensity and Viscosity Ratio** (varsayılan): türbülans yoğunluğu I (%) ve türbülans viskozite oranı μ_t/μ. Fluent varsayılanı %5 ve 10.
    Serbest uçuş/rüzgâr tüneli kanadı için tipik: I = %0.05-0.1, μ_t/μ = 0.01-1 (NASA TMR NACA 0012 değerleri: %0.052 ve 0.009).
  - **Intensity and Length Scale:** I ve türbülans uzunluk ölçeği l [m] (kanal: l ≈ 0.07 × hidrolik çap).
  - SA için ayrıca **Modified Turbulent Viscosity** (ν̃, m²/s).
  Diyalog girdiğiniz değerlerden hesaplanan k, ε, ω, ν̃'yi canlı gösterir.

**Solution Methods:**
- *Pressure-Velocity Coupling:* SIMPLE veya SIMPLEC.
- *Gradient:* Green-Gauss Cell Based. *Pressure:* Standard (Rhie-Chow).
- *Momentum* ve *Turbulent Kinetic Energy / Dissipation* ayrıklaştırması: **First Order Upwind** (kararlı, daha az doğru; ıraksayan bir
  çözümü başlatmak için) veya **Second Order Upwind** (sonuç için kullanılması gereken; sınırlayıcılı). Tipik iş akışı: ilk birkaç yüz iterasyon
  First Order, sonra Second Order ile devam (restart).

**Solution Controls - Under-Relaxation Factors:** Her iterasyonda değişkene, hesaplanan yeni değerin yalnız bir kesri eklenir:
φ_yeni = φ_eski + α (φ_hesaplanan − φ_eski). α küçükse çözüm yavaş ama kararlı ilerler, büyükse hızlı ama ıraksayabilir. Yakınsamış sonucu
değiştirmez; sadece oraya nasıl gidildiğini etkiler. Varsayılanlar: Pressure 0.3, Momentum 0.7, k / ε / ω / ν̃ 0.8, Turbulent Viscosity 0.6.
Iraksarsa önce Momentum 0.5, Pressure 0.2 deneyin (SIMPLEC'te 0.9/0.9 da olabilir).

**Solution Initialization:** *Standard Initialization*, *Compute from:* bir giriş/farfield patch'i seçin (hız ve türbülans o patch'ten alınır)
→ **Initialize**.

**Run Calculation:** iterasyon sayısı. CL/CD/CM **her iterasyonda** hesaplanır (eski "kuvvetleri her N iterasyonda hesapla" ayarı kaldırıldı:
N > 1 iken grafik basamaklı görünüyordu). Kuvvet grafiği ilk iterasyonların fiziksel olmayan değerlerini (düzgün başlangıç alanı) eksen
sınırına katmaz; son 100 iterasyondaki ΔCL, ΔCD alt satırda yazar. Katsayılar çok büyürse (|C| > 1000) "çözüm ıraksıyor" uyarısı çıkar; o zaman
grafikteki sıçramalar çözümün ıraksamasıdır, grafik hatası değildir: residual'lara bakın.

## Proje dosyası, durdurma ve devam (v0.6.7)
- **File > Save project…** tek bir `.cfdproj` dosyası yazar: bütün ayarlar (Models, Materials, Boundary Conditions, Solver,
  Initialization, Convergence), mesh dosyası ve son çözüm (sonuç alanları, yüzey verisi, restart dosyası, log). Dosyayı başka bir
  bilgisayara taşıyabilirsiniz.
- **File > Open project…** her şeyi geri yükler; çözüm otomatik görünür ve **Devam** düğmesi kaydedilmiş çalışmayı kaldığı yerden sürdürür.
- **Durdur** sonrası **Devam** çözümü kaldığı iterasyondan sürdürür. **Çalıştır** ise analizi 0. iterasyondan başlatır; bu durumda
  uygulama sorar ("Kaldığı yerden devam et" / "Sıfırdan başlat" / "İptal"). *Number of Iterations* toplam iterasyon sayısıdır;
  devam ederken gerekirse kendiliğinden artırılır.
- Kapatırken kaydedilmemiş çözüm veya değişiklik varsa uygulama sorar.

## Sonuçlar: akış görüntüleme (v0.6.1)
Çözüm bitince sağ üstte **Sonuçlar (Contours / Streamlines)** sekmesi açılır (Fluent "Graphics" karşılığı):
- **Tür:** Contours (kontur), Streamlines (akım çizgileri), Pathlines (girişteki bir hattan bırakılan parçacıkların yörüngeleri),
  Velocity Vectors.
- **Contours of:** Static Pressure, Dynamic Pressure (½ρ|u|²), Total Pressure, Pressure Coefficient, Velocity Magnitude, X/Y Velocity,
  Vorticity Magnitude; türbülans modeline göre k, ε, ω, ν̃, Turbulent Viscosity Ratio, Wall Distance. Basınçlar gauge'dir.
- Renk haritası **TURBO**. Hücre değerleri düğümlere aktarılıp ara değerleri doğrusal enterpolasyonla doldurulur, yani renkler hücreden
  hücreye yumuşak geçer (Fluent "Node Values"). *Banded* seçeneği N seviyeli (kademeli) kontur çizer; kontur çizgileri ve mesh kenarları
  isteğe bağlı.
- **Görünüm alanı:** kanat çevresi, kanada yakın, tüm alan veya araç çubuğundaki büyüteçle seçtiğiniz bölge ("Mevcut yakınlaştırma" seçip
  Display'e basın). Görüntüyü kaydetmek için araç çubuğundaki disket simgesi veya File > Save image.

## Yakınsama: kuvvet katsayısı kriteri (v0.6.1)
Residual'lar hedefin altına indiği halde CL hâlâ yavaşça değişebilir (kanat etrafındaki dolaşımın oturması, özellikle dış sınır uzaksa,
binlerce iterasyon sürer). **Convergence** sekmesindeki *"CL ve CD de sabitlenmeden durma"* seçeneği (varsayılan açık) bu durumda çözümü
durdurmaz: son N iterasyonda (varsayılan 200) CL ve CD'nin değişimi göreli 1e-4'ün altına inene kadar devam eder. İterasyon sayısını yeterince
büyük verin (ör. 10000); kriter sağlanınca çözücü kendisi durur. "Çözücü bellek tahmini" yalnızca bir tahmindir, bir sınır değildir.

## Kanat (airfoil) analizi - Spalart-Allmaras (v0.5)
Önerilen iş akışı (Pointwise C-grid veya O-grid, .su2 mesh dosyası):
1. **Mesh aç.** Mesh sekmesinde *Mesh birimi / ölçek* kutusu: Pointwise'a XFLR5/Selig `.dat` ile girilen airfoil'ler genellikle **chord = 1**
   olarak normalize edilmiştir ve mesh dosyasında birim yoktur; çözücü koordinatları **metre** kabul eder. İki doğru yol vardır:
   - Gerçek boyutta çözmek: *Referans uzunluğunu (chord) belirle…* düğmesi → gerçek chord'u girin (ör. 0.25 m). Dosya değişmez; ölçek case'e yazılır.
   - Chord = 1 m bırakmak: hız ve viskoziteyi aynı Reynolds sayısını verecek şekilde seçin. Aynı Re ve Mach'ta CL, CD, CM, Cp, Cf **aynıdır** (dinamik benzerlik).
2. **Boundary Conditions:** airfoil → `wall_noslip`; dış sınır → `farfield` (hız büyüklüğü + hücum açısı; u∞·n < 0 olan yüzler giriş, diğerleri basınç çıkışı olur).
   C-grid'in arka düzlemi için de `farfield` (veya `pressure_outlet`) kullanın. Dış sınırı **wall_slip yapmayın** (v0.4'teki 28 m hatasının kaynağı buydu).
   Türbülans giriş değerleri: yukarıdaki *Turbulence* grubu (v0.6; eski `ν̃/ν` girdisi olan case'ler okunmaya devam eder).
3. **Monitors** sekmesi (*Referans değerleri*): "otomatik" seçiliyken L (chord = no-slip duvarların en uzak iki noktası, yani LE→TE), A = L×1 m (2B),
   U∞ ve hücum açısı (farfield BC'den), ρ (malzemeden), moment noktası (c/4) doldurulur. **Re = ρU∞L/μ**, Mach ve y+ = 1 için ilk hücre tahmini gösterilir.
   Hangi duvarların kuvvete katılacağı listeden seçilir. Otomatik kutusunu kaldırıp her değeri elle girebilirsiniz.
4. **Models:** steady / incompressible / spalart_allmaras. **Solver:** önerilen başlangıç
   SIMPLE, Momentum 0.7, Pressure 0.3, Momentum ayrıklaştırması **Second Order Upwind**, türbülans First Order Upwind.
   **Initialization:** Compute from = farfield.
5. **Çalıştır.** *Iterations* (residual'lar, ν̃ dahil), *Kuvvetler (CL/CD/CM)* (her iterasyonda canlı) sekmeleri dolar.
   Bitince *Yüzey (Cp/Cf/y+)* sekmesi üst/alt yüzey dağılımlarını ve basınç/viskoz ayrımlı katsayıları gösterir.
   Mesh görünümünde `solution: nuTilde`, `mu_t/mu`, `wall_distance`, `cell_Re` alanları seçilebilir.
6. **y+ kontrolü:** bu platformdaki SA **duvar fonksiyonu kullanmaz** (low-Re, duvar çözünürlüklü). Yüzeyde y+ ≈ 1 (en fazla birkaç) olmalıdır;
   çözüm sonrası y+ çözülmüş duvar kayma gerilmesinden hesaplanır ve büyükse uyarı verilir.
7. **Ağ önerileri:** hücum kenarında yeterli çözünürlük kritik (emme tepesinin arkasındaki ters basınç gradyanı). NACA 0012, α = 10° testinde
   LE kümelenmesini artırmak CL'yi 0.945'ten 1.079'a çıkardı (docs/VALIDATION_RESULTS.md).
8. **Re < ~5×10⁵:** SA (ft2'siz) sınır tabakasını baştan sona türbülanslı kabul eder; laminer bölge / laminer ayrılma kabarcığı modellenmez
   (geçiş modeli yok). Çözücü çalıştırmadan önce uyarır.

Çıktı klasöründe ek dosyalar: `surface.csv` (her duvar yüzü: p, τ_w vektörü, d_n, y+), `surface_distribution.csv` (x/c, üst/alt, Cp, Cf, y+),
`forces.json` (CL/CD/CM basınç+viskoz ayrı, referans değerleri, tanımlar, y+ özeti). `result.vtu` içinde `nuTilde`, `mu_t`, `mu_t_over_mu`, `wall_distance`.

## Reynolds sayısı hakkında
Reynolds sayısı **hücre hücre hesaplanıp çözücüye verilmez.** Çözücü her hücrede Navier-Stokes denklemlerini ρ ve μ ile çözer; Re yalnızca
**benzerlik parametresidir**: rejimi (laminar/geçiş/türbülanslı) seçmek, y+ için ilk hücre yüksekliğini tahmin etmek ve sonuçları normalize etmek için
kullanılır. Bu yüzden referans uzunluğu doğru olmalıdır: cismin karakteristik uzunluğu (airfoil'de chord), **dış domain değil**.
Yerel, hücre bazlı büyüklükler ayrı tanılardır: hücre Reynolds sayısı ρ|u|h/μ (`cell_Re` alanı) ve duvar y+ (her duvar yüzü için).

## Dış akış: velocity_inlet ile
`farfield` yerine giriş/çıkışı ayrı patch'lere bölünmüş dış sınır kullanacaksanız: `velocity_inlet` > "Düzenle…" > "Akış yönünü vektörle belirt" kutusunu
işaretleyin, hücum açısını girin. Aksi halde hız sınıra dik içeri verilir (kanal girişi için doğru, dış sınır için yanlış).
Çözücü çalıştırmadan önce Monitors sekmesindeki referans değerlerinden Re'yi hesaplar; laminar seçiliyken Re > 2000 ise Spalart-Allmaras'a geçmeyi önerir.
