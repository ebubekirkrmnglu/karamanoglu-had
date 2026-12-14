# Doğrulama (Validation) - v0.6.0

Güncel ölçülmüş sonuçlar: `docs/VALIDATION_RESULTS.md` (`validate.bat` ile yeniden üretilir).
Otomatik kabul testleri: `tests/test_validation_benchmarks.py`, `tests/test_solver.py`.

**Kapsam:** 2B, kararlı, sıkıştırılamaz çözücü: laminar ve (v0.5) Spalart-Allmaras. Diğer türbülans modelleri, sıkıştırılabilir çözücü,
3B, geçici akış: **doğrulanmadı / uygulanmadı.** SA sonuçları: `docs/VALIDATION_RESULTS_SA.md` (`python -m cfd.validation.run_all --sa`).

## Benchmark tanımları ve kabul kriterleri (sonuçlara bakılmadan önce belirlendi)
| Benchmark | Referans | Hata ölçütü | Kabul kriteri |
|---|---|---|---|
| Lid-driven cavity Re=100, 32x32, SIMPLEC + linear upwind | Ghia, Ghia, Shin (1982) Tablo I (u, x=0.5), 17 nokta | göreli L2, maks. mutlak | göreli L2 < %2, maks. hata < 0.01 |
| Aynı, v-hızı (y=0.5), 8 çapraz doğrulanmış nokta | Ghia (1982) Tablo II | göreli L2 | < %6 |
| Cavity Re=1000, 48x48 (kaba ağ) | Ghia (1982) Tablo I | göreli L2 | < %6 |
| 1. mertebe vs 2. mertebe konveksiyon | - | RMSE | 2. mertebe daha doğru olmalı |
| Poiseuille Re=10 (kanal, düzgün giriş, 0.8L'de gelişmiş profil) | analitik u = 6Ū(y/H)(1-y/H), dp/dx = -12μŪ/H² | göreli L2, dp/dx hatası | profil < %1, dp/dx < %2 |
| Couette (üst duvar hareketli, iki uçta p=0) | analitik u = U y/H, v=p=0 | maks. mutlak hata | < 1e-5 |
| Ağ bağımsızlığı (cavity, u_min, 8/16/32 ve 16/32/64) | Richardson / GCI (Roache, Fs=1.25) | gözlenen mertebe p, GCI | monoton, 1 < p < 3.5, GCI < %5 |
| Gevşetme (under-relaxation) faktöründen bağımsızlık | - | iki α_u için çözüm farkı | < 1e-5 (Majumdar Rhie-Chow) |
| Süreklilik | - | hücre kütle dengesi toplamı | yakınsamada < 1e-6 |

## Non-orthogonal ve çarpık ağlar
Cavity Re=100 ve Poiseuille; üçgen ağ (kareler ikiye bölünmüş), rastgele bozulmuş dörtgen (düğümler yerel kenarın %40'ı kadar oynatılmış) ve
bozulmuş üçgen ağlarda çalıştırıldı. **Dürüstlük notu:** bu kriterler (üçgen/bozulmuş cavity göreli L2 < %1.5-2; Poiseuille profil < %2, dp/dx < %3)
Kartezyen kriterlerin aksine *keşif çalıştırmalarından sonra* (yaklaşık 2 kat marjla) belirlendi.
Bu çalışma iki gerçek hatayı ortaya çıkardı ve düzeltildi (üçgen ağda hata ağ inceldikçe %3'te takılı kalıyordu):
1. Rhie-Chow basınç terimi `∇p·S` ile karşılaştırılıyordu; non-orthogonal ağda doğru form `D·Γ·((p_N-p_P) - d·∇p_f)`.
2. Yüz değerleri yüz merkezine olan mesafe ağırlığıyla enterpole ediliyordu; hücre merkezlerini birleştiren doğrunun yüzü kestiği nokta
   esas alınmalı ve skewness düzeltmesi (`½(∇φ_o+∇φ_n)·(x_f - x_i)`) eklenmeli. (Regresyon testi: `test_triangle_mesh_is_consistent_under_refinement`.)
Bu ağlarda hata Kartezyen ile aynı mertebede (≈ %0.3-0.4, Ghia referansının kendi belirsizliği düzeyi).
**Hâlâ doğrulanmadı:** yüksek aspect-ratio'lu sınır tabakası hücreleri, O-grid/C-grid ve gerçek Pointwise ağları (yalnızca kalite analizi yapıldı).

## C++ çekirdek doğrulaması
1. **Referansla eşdeğerlik:** aynı case (kartezyen, üçgen, bozulmuş ağ) hem NumPy hem C++ ile 1e-9 hedefiyle çözüldü: iterasyon sayıları ±3 içinde,
   u, v, p farkları < 1e-6 (ölçülen: 1e-9...1e-11). `tests/test_cpp_engine.py::test_cpp_matches_python_reference`.
2. **İş parçacığı bağımsızlığı:** 1, 3, 4, 8 iş parçacığı aynı iterasyon sayısı ve fark < 1e-12.
3. **Ghia cavity** (C++, 64x64 testte, 128x128 raporda): Re=100 göreli L2 < %1 (önceden belirlenen kriter). Poiseuille: üç ağ tipinde profil < %2, dp/dx < %3.
4. **3B tutarlılık (deneysel, doğrulama DEĞİL):** 2B cavity ön/arka simetri düzlemleriyle ekstrüde edildi; hacim-ağırlıklı RMS fark ağ inceldikçe azalıyor
   (8→16→32: 5.7e-4 → 2.6e-4 → 1.5e-4), max fark lid köşesinde (tekil nokta) ~2e-3 civarında kalıyor.
   Çıkarım: z-yönü difüzyon terimleri 3B matrisin aP'sine girdiği için Rhie-Chow katsayısı 2B'den bir miktar farklı; bu bir hata sayılmadı ama
   referans veriyle (ör. 3B kapaklı oyuk, duct akışı) **doğrulanmadı**.

5. **C++ mesh ön-işleme eşdeğerliği:** aynı problem (kartezyen, üçgen, bozulmuş dörtgen, 3B hex, prizma, tetra) hem Python ön-işlemeyle hem C++ çekirdeğin .su2 dosyasını doğrudan okumasıyla
   çözüldü: hücre merkezleri < 1e-12, u/v/p < 1e-8, iterasyon sayısı ±2. Wine altında 3B prizma ağında Windows exe Linux ile **bit düzeyinde aynı** (fark 0.0).
   Hata yolları: açık sınır, eşleşmeyen marker yüzü, bozuk dosya, periodic/multi-zone, case-mesh patch adı uyuşmazlığı. **Piramit hücresi testsiz.**

## Bu sürümde bulunan ve düzeltilen çözücü hataları (kayıt için)
- Rhie-Chow'da SIMPLEC katsayısı kullanılıyordu: yakınsamış çözüm bağlaşım türüne ve α_u'ya bağlıydı. Düzeltildi (RC'de V/aP, düzeltmede SIMPLEC katsayısı).
  Sonuç: SIMPLEC daha az "hızlı" yakınsıyor (cavity 32x32: 70 -> ~220 iterasyon) ama sonuç artık bağlaşımdan bağımsız.
- Simetri yüzlerinin implicit difüzyon payı `aP`'ye giriyordu: D = V/aP'den çıkarıldı (hem NumPy hem C++).
- **Windows başlangıç kilitlenmesi (kullanıcı raporu):** çözücü süreci stdin'i okuyan iş parçacığıyla başlıyordu; Windows'ta başlangıç, stdin'e bir satır yazılana kadar (Duraklat/Devam) takılıyordu. Kontrol kanalı dosyaya taşındı, stdin kapatıldı (Linux'ta yeniden üretilemedi; neden Windows'ta doğrulanmadı, ama stdin kullanımı tamamen kalktı).
- Çözücü çıktısı Windows konsol kod sayfasıyla yazılıyordu (Türkçe karakterler bozuk): UTF-8'e sabitlendi (testli).
- C++ çekirdek `nan` değerlerini geçersiz JSON olarak yazıp `JSONDecodeError` veriyordu: ıraksama artık açık 'Divergence' hatası (testli).
- C++ BiCGStab duruş ölçütü |b|'ye göreliydi: yakınsamaya yakın hız alanı donuyordu; başlangıç residual'ına göreli yapıldı.

## Ölçülen özet (ayrıntı: VALIDATION_RESULTS.md, C++ motoruyla üretildi)
Cavity Re=100 32x32: göreli L2 ≈ %0.34 (Ghia'nın kendi 129x129 ağında C++ ile: %0.49; hata Ghia referansının belirsizliği düzeyinde doyuyor);
Re=1000 64x64: %2.1, 128x128: %0.78; üçgen/bozulmuş ağlar (32x32): %0.27-0.39; Poiseuille profil %0.29-0.76, dp/dx %0.35-0.89; Couette ≈ 5e-8;
gözlenen ağ mertebesi p ≈ 1.9, GCI ≈ %0.52; **SIMPLE ve SIMPLEC yakınsamış çözümde birebir aynı sonucu veriyor** (bağlaşım bağımsızlığı).

## Referans verisi kaynağı
- Ghia u-profilleri (Re=100, Re=1000): OpenLB `cavity2d.cpp` içindeki 17 noktalık diziler (Ghia vd. Tablo I).
- Ghia v-profili Re=100: yalnızca herkese açık ders materyalinde çapraz doğrulanabilen 8 nokta kullanıldı.
- Ghia'nın kendi değerleri 129x129 ağdan gelir ve ayrıklaştırma hatası taşır: ağımız inceldikçe hata ~%0.3'te doyar ve
  ekstrapole edilmiş u_min (-0.2140) Ghia'nın tablosundaki (-0.2109) değerden ~%1.5 farklıdır. Bu çözücü hatası değil referansın sınırıdır.

## Residual tanımları
- x/y-hız: Σ|b - A u| / (Σ|aP| · U_ref), U_ref = sınırdaki en büyük hız.
- süreklilik: hücre kütle dengesi toplamı, ilk 5 iterasyondaki maksimuma göre ölçeklenir (Fluent tarzı).
Residual'ın düşmesi tek başına doğruluk kanıtı değildir; kütle dengesi ve ağ bağımsızlığı ayrıca kontrol edilmelidir.

## Bilinen sınırlamalar
- Konveksiyon: upwind (1. mertebe), linear upwind ve central (ertelenmiş düzeltme, limiter YOK; yüksek Re'de salınım olabilir).
- Sınır yüzlerinde non-orthogonal difüzyon düzeltmesi yok (iç yüzlerde var). Üçgen/bozulmuş ağlarda doğrulandı (yukarıda); O-grid ve yüksek en-boy oranlı ağlar doğrulanmadı.
- Lineer çözücü: NumPy referansı 60 000 hücreye kadar doğrudan LU. C++ motoru basınç için AMG-PCG, momentum için BiCGStab kullanır (1M hücrelik 2B'ye kadar ölçüldü; yüksek en-boy oranlı ağlarda ölçülmedi).
- Çıkışta geri akış (backflow) basit işlenir; büyük geri akışta yakınsama bozulabilir.
- C++ motoru OpenMP ile çok çekirdek kullanır; hız ölçeklenmesi geliştirme ortamında (1 çekirdek) ölçülemedi. NumPy referansı tek çekirdek.


## Spalart-Allmaras (v0.5)
| Benchmark | Referans | Kabul kriteri |
|---|---|---|
| NASA TMR 2B düz levha, Re = 5×10⁶/m, levha boyu 2; 3 ağ (40×30, 80×60, 160×120 hücre) | CFL3D 545×385: Cf(x=0.97) = 0.0027056, CD = 0.0028599 (L_ref = 2) | hata ağ inceldikçe azalır; 80×60'ta < %2 (önceden belirlendi). Otomatik test: `tests/test_turbulence_sa.py` |
| NACA 0012, Re = 6×10⁶, α = 10°, C-grid | TMR sayısal analiz, M = 0.15, en ince ağlar: CL 1.0909-1.0911, CD 0.012270-0.012275 | CL: Prandtl-Glauert sıkıştırılamaz eşdeğerine (1.0786) göre < %2; CD < %15 (orta ağ) |
| NACA 0012, α = 0° | TMR doğrulama sayfası (SA, 897×257): CD ≈ 0.0082 (bu değer kaynaktan doğrudan alıntılanmadı; **doğrulanmamış referans**) | CD < %15 |

**Dürüstlük notları:**
- Düz levha kriteri çalıştırmadan önce belirlendi. Fark ağ inceldikçe %2.3 → %0.9 → %0.8'e düştü; kalan ~%0.8'in bir kısmı beklenen
  sıkıştırılabilirlik farkıdır (TMR M = 0.2; referans-sıcaklık yöntemiyle sıkıştırılamaz Cf ≈ %0.4 daha yüksek).
- NACA 0012 kriterleri ilk çalıştırmadan **sonra** konuldu. İlk çalıştırmalar iki gerçek sorunu ortaya çıkardı:
  (1) dahili O-grid üreticisi çok ince ilk hücrede LE/TE'de ~90° çarpık hücre üretiyordu → C-grid üreticisi yazıldı;
  (2) sınırlayıcısız `linear_upwind` yüksek en-boy oranlı ağlarda ıraksıyordu → Venkatakrishnan sınırlayıcısı eklendi; hacme dayalı ε ile
  sınırlayıcı neredeyse her yerde etkin oldu (CL 0.945, CD 0.027) → "Wang" ölçeklemesine geçildi. Sonra LE kümelenmesi artırılınca
  (ayrı LE/TE kümelenmesi) α = 10° sonucu CL 1.079'a geldi. Yani ağ ve şema ayarları NACA 0012'ye bakılarak seçildi; bunlar ayar parametresi
  değil (model sabitleri dokunulmadı), ama bağımsız bir ikinci airfoil vakası henüz koşulmadı.
- Referans çözümler sıkıştırılabilir (M = 0.15-0.2); bu çözücü sıkıştırılamaz. Karşılaştırma bu farkla birlikte okunmalıdır.
- Farfield bu testlerde 100 c (TMR: 500 c). Uzak alan mesafesinin CL'ye etkisi ayrıca ölçülmedi.
- Gerçek Pointwise ağıyla SA çözümü bu ortamda denenmedi.

### NACA 0012 ağ çalışması (Re = 6×10⁶; ölçülen, 2 çekirdek)
| ağ (C-grid) | hücre | α | CL | CD | CD_p | CD_v | tepe bellek |
|---|---|---|---|---|---|---|---|
| (129 + 2×48) × 96 | 33 792 | 0° | 0.0000 | 0.00876 | 0.00189 | 0.00686 | 45 MB |
| (257 + 2×64) × 128 | 81 920 | 0° | 0.0000 | 0.00859 | 0.00172 | 0.00687 | 101 MB |
| (129 + 2×48) × 96 | 33 792 | 10° | 1.0787 | 0.01354 | 0.00746 | 0.00608 | 44 MB |
| (257 + 2×64) × 128 | 81 920 | 10° | 1.0792 | 0.01323 | 0.00701 | 0.00622 | 100 MB |

α = 10°: CL ağdan bağımsız (%0.05 değişim) ve TMR'nin sıkıştırılamaz eşdeğerine (1.0786) %0.06 yakın; CD ince ağda +%7.8 (TMR 0.012272) ve
ağ inceldikçe azalıyor (sıkıştırılabilirlik farkı da CD'de küçük bir pay taşır). α = 0°: CD 0.00859, ağ inceldikçe azalıyor.
Bellek: SA ile ölçülen tepe ≈ 1.23 KB/hücre (Python ön-işleme yolu) → 6 milyon 2B hücre ≈ 7.4 GB (doğrusal ekstrapolasyon; ölçülmedi).


## İki-denklem türbülans modelleri (v0.6)
Otomatik rapor: `python -m cfd.validation.run_all --rans` → `docs/VALIDATION_RESULTS_RANS.md`. Testler: `tests/test_turbulence_2eq.py`.
Aşağıdaki değerler bu ortamda (2 çekirdek, Linux) ölçüldü.

### NASA TMR düz levha, 80×60 ağ (ilk hücre 2×10⁻⁶, y+ < 0.6), Re = 5×10⁶/m; giriş I = %1, μ_t/μ = 1
Kabul kriteri (önceden belirlendi): Cf(x = 0.97) ve CD, CFL3D-SA referansının ±%5'i içinde.

| model | Cf(0.97) | hata | CD | hata |
|---|---|---|---|---|
| Spalart-Allmaras | 0.002731 | +0.94 % | 0.002886 | +0.91 % |
| Standard k-ε (EWT) | 0.002678 | −1.01 % | 0.002880 | +0.70 % |
| RNG k-ε (EWT) | 0.002594 | −4.11 % | 0.002801 | −2.07 % |
| Realizable k-ε (EWT) | 0.002593 | −4.15 % | 0.002798 | −2.17 % |
| Wilcox k-ω | 0.002780 | +2.76 % | 0.002965 | +3.69 % |
| SST k-ω | 0.002654 | −1.90 % | 0.002810 | −1.75 % |

### NACA 0012, Re = 6×10⁶, 129×48×96 C-grid (orta ağ, farfield 100 c), SIMPLE 0.7/0.3, Second Order Upwind
Serbest akım türbülansı I = %0.1, μ_t/μ = 1 (kanada gelene kadar ~%0.02'ye söner; TMR: %0.052). Referans (TMR, en ince ağlar, M = 0.15):
SA α = 10°: CL 1.0910, CD 0.01227; SST(-V) α = 10°: CL 1.077-1.081, CD 0.0123-0.0126; SST α = 0°: CD 0.00805-0.00828.
Bu orta ağda SA'nın CD'si kendi ince-ağ değerinin ~%10 üstündedir (ağ hatası; VALIDATION_RESULTS_SA.md); diğer modeller aynı ağda benzer sapma gösterir.

| model | α = 0°: CD | α = 10°: CL | α = 10°: CD (CD_p / CD_v) |
|---|---|---|---|
| Spalart-Allmaras | 0.00873 | 1.0787 | 0.01354 |
| Standard k-ε | 0.00870 | 1.0907 | 0.01388 (0.00746 / 0.00642) |
| RNG k-ε | - | 1.0893 | 0.01370 (0.00739 / 0.00630) |
| Realizable k-ε | - | 1.0843 | 0.01364 (0.00748 / 0.00616) |
| Wilcox k-ω | 0.00886 | 1.0760 | 0.01377 (0.00735 / 0.00643) |
| SST k-ω | 0.00839 | 1.0672 | 0.01325 (0.00729 / 0.00596) |

α = 0°'da tüm modellerde CL = 0 (simetri; 10⁻⁵ altında). SST α = 0° CD, TMR aralığının %1-4 üstünde.

### Bu sürümde bulunan ve düzeltilen hatalar (iki-denklem modelleri)
1. **ω'nın firar kenarında sıfıra düşmesi:** ω duvardan ilk hücreye ~10⁸ kat değiştiği için eğri/çarpık duvar hücrelerinde açık ortogonal-olmayan
   difüzyon düzeltmesi büyük sahte kaynak/kuyu üretiyordu. Sonuç: Wilcox k-ω 2. iterasyonda ıraksıyordu; SST, α = 0°'da asimetrik çözüm ve
   iki kat CD (0.0170) veriyordu, düz levhada (ortogonal ağ) ise doğruydu. Düzeltme: sınırlı düzeltme + Patankar. Sonra SST α = 0° CD 0.00839.
2. **ε'nun tek serbest akım hücrelerinde tabana düşmesi** (standard/RNG k-ε NACA 0012'de 12-24. iterasyonda ıraksıyordu): k, ε, ω alanı
   ~20 mertebeye yayıldığı için doğrusal çözücünün residual-normu toleransı küçük değerleri çözmüyordu. Düzeltme: sistem |φ_eski| ile
   ölçeklenerek çözülür; ayrıca sınırlı (bounded) konveksiyon ve üretim sınırlayıcı.
3. Restart kesintisiz değildi (alt-gevşetilmiş μ_t saklanmıyordu); restart dosyasına μ_t eklendi.
