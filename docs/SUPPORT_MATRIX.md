# Destek matrisi (v0.6.0) - gerçek durum

## Mesh okuma
| Format | Durum | Not |
|---|---|---|
| SU2 `.su2` | **Uygulandı + testli** | ASCII, 2B/3B, line/tri/quad/tet/hex/prism/pyramid; multi-zone ve periodic: açık hata |
| Gmsh `.msh` | **Uygulandı + testli** | v2.2 (meshio ile yazılmış dosya) ve v4.1 ASCII (elle yazılmış dosya) test edildi; binary meshio'ya dayanır, **test edilmedi**; yalnız 1. derece elemanlar |
| VTK/VTU | **Uygulandı + testli** | Yalnız hücreler; patch yoksa rapor uyarır |
| CGNS | **Doğrulanmamış** | HDF5, tek yapılandırılmamış zone. Sentetik dosyayla test edildi; **gerçek Pointwise/ANSYS CGNS dosyası denenmedi**. ADF ve yapılandırılmış zone: açık hata |
| OpenFOAM polyMesh, Fluent .msh/.cas, Nastran, Plot3D | **Yok** | Aşama 3 |

## Mesh üretimi
| Özellik | Durum |
|---|---|
| Dikdörtgen H-grid (quad, uç oranı ile kümeleme) | Uygulandı + testli |
| NACA 4 hane O-grid | Uygulandı. **Bilinen sınırlama:** çok ince ilk hücrede (≈1e-6 c) LE/TE'de ~90° non-orthogonality; SA için C-grid kullanın |
| **C-grid (airfoil, iz kesiği, ayrı LE/TE kümelenmesi, iz ilk-hücre büyümesi)** | **Uygulandı + testli** (v0.5; NACA 0012 SA doğrulaması bu ağla). Cebirsel, eliptik düzgünleştirme yok |
| Tri/tet, prism, polyhedral, yerel/eğrilik tabanlı inceltme | **Yok** (sonraki aşamalar) |

## Mesh kalitesi (hepsi testli)
hacim/alan, aspect ratio, skewness, non-orthogonality, scaled Jacobian, komşu boyut oranı, negatif/ters hücre, açık sınır,
bağlantısız bölge, non-manifold yüz, kullanılmayan düğüm, **bölge bazlı** istatistik (her patch'in komşu hücreleri + iç bölge),
duvar ilk-katman yüksekliği ve tahmini büyüme oranı.

## Fizik / çözücü (Aşama 2)
| Özellik | Durum |
|---|---|
| 2B, kararlı, sıkıştırılamaz, laminar, sabit ρ-μ; SIMPLE ve SIMPLEC; Rhie-Chow; upwind / linear upwind / central; kartezyen, üçgen ve çarpık ağlar | **Uygulandı + doğrulandı** (docs/VALIDATION.md). O-grid / yüksek en-boy oranı: doğrulanmadı |
| BC: wall_noslip, wall_moving, velocity_inlet, pressure_outlet, symmetry, wall_slip | Uygulandı (cavity, Poiseuille, Couette ile test edildi; symmetry ve wall_slip **ayrı doğrulama testi yok**) |
| **BC: farfield (sıkıştırılamaz; u∞·n işaretine göre giriş/çıkış)** | **Uygulandı + testli** (v0.5; düzgün akış kesinliği, Python=C++; NACA 0012 ile kullanıldı) |
| **Spalart-Allmaras (SA-noft2), 2B, kararlı, sıkıştırılamaz, C++ motoru** | **Uygulandı + doğrulandı** (v0.5): NASA TMR düz levha Cf(0.97) ve CD (3 ağ), NACA 0012 Re=6M α=0°/10° (docs/VALIDATION_RESULTS.md). Duvar fonksiyonu yok (y+≈1) |
| SA 3B | **Deneysel** (çalışır, referansla doğrulanmadı) |
| **k-ε: Standard, RNG, Realizable (Enhanced Wall Treatment); k-ω: Wilcox 1988, SST-2003** - 2B, kararlı, sıkıştırılamaz, C++ motoru | **Uygulandı + doğrulandı** (v0.6): TMR düz levha Cf(0.97), CD her model ±%5; NACA 0012 Re=6M (Realizable, SST, Wilcox, k-ε: docs/VALIDATION.md). Duvar fonksiyonu yok (y+≈1) |
| Aynı modeller 3B | **Deneysel** |
| Türbülans giriş değerleri (Fluent: Intensity + Viscosity Ratio / Length Scale / ν̃), geri akış değerleri | Uygulandı + testli |
| First / Second Order Upwind (momentum ve türbülans ayrı seçilir) | Uygulandı |
| Duvar mesafesi (k-d ağacı, kesin) | Uygulandı + testli |
| **Kuvvetler CL/CD/CM (basınç+viskoz ayrı), Cp, Cf, y+ (çözümden), canlı katsayı geçmişi** | **Uygulandı + testli** (C++ ve Python integrali 1e-9 aynı) |
| Referans değerleri (otomatik chord/alan/hız/açı/c4, düzenlenebilir), Re/Mach gösterimi | Uygulandı + testli |
| Mesh ölçeği (birim / chord'a göre) | Uygulandı + testli (.su2 doğrudan okuma = Python yolu) |
| limited_linear_upwind (Venkatakrishnan) | Uygulandı (Python ve C++) |
| **C++ çekirdek (bin/cfdsolve[.exe])**: OpenMP, AMG-PCG basınç çözücü, 2B/3B, Python referansıyla birebir aynı sonuç (1e-9) | Uygulandı + testli (Linux). **Windows .exe yalnızca Wine altında çalıştırıldı**, gerçek Windows'ta denenmedi |
| 3B laminar sıkıştırılamaz (C++ motoru) | **Deneysel**: ekstrüde 2B cavity ile tutarlılık testi (hacim-ağırlıklı RMS fark ağ inceldikçe azalıyor); referans veriyle doğrulanmadı |
| Çok çekirdekli sonuç bağımsızlığı (1/3/4/8 iş parçacığı aynı sonuç) | Testli (1 fiziksel çekirdekli ortamda; **hız ölçeklenmesi ölçülmedi**) |
| **C++ çekirdeğin .su2 mesh dosyasını doğrudan okuması** (topoloji, geometri, VTU yazımı C++'ta): 2B/3B, tri/quad/tet/hex/prizma/piramit | Uygulandı + testli (Python ön-işlemesiyle 6 mesh tipinde aynı çözüm, <1e-8; Wine'da bit-düzeyinde aynı). Piramit **testsiz**. Multi-zone/periodic: açık hata |
| Diğer mesh formatları (Gmsh, VTU, CGNS) C++ çekirdekle | Python yolundan (ek bellek ~0.9 KB/hücre 2B); C++ okuyucu yok |
| Çok büyük mesh için arayüzsüz çalıştırma (`run_solver.bat`) | Uygulandı; 6M hücrede **denenmedi** |
| MPI / çok düğümlü, mesh bölütleme | **Yok** (planlı) |
| Çözücünün ayrı süreçte çalışması, duraklat/devam/durdur, restart, VTU/CSV/NPZ çıktısı | Uygulandı + testli (Python ve C++ motoru) |
| Başlatma: standart (düzgün değer) ve restart | Uygulandı. Hybrid/patch başlatma: yok |
| Enerji denklemi, sıkıştırılabilir akış, geçici akış, PISO | **Yok** (planlı) |
| Türbülans: Transition SST, RSM, LES, DES | **Yok** (planlı; arayüzde seçilemez). LES/DES geçici (transient) çözücü gerektirir |
| Daha güçlü AMG (yumuşatılmış agregasyon), MPI | **Yok** |
Diğer hazır parçalar: birim sistemi (gauge/absolute dahil), malzemeler (hava, N2, O2, su; Sutherland), y+ ilk hücre tahmini,
case modeli + doğrulama, kaynak algılama.

## Bilinen eksikler
- Windows'ta çalıştırma bu ortamda (Linux) **denenmedi**; `.bat` dosyaları yazıldı ama Windows'ta test edilmedi.
- PyVista etkileşimli görüntüleyici Qt içinde başsız ortamda doğrulanamadı; çevrimdışı PyVista render'ı ve Matplotlib yedek görüntüleyici test edildi.
- Streamline, vektör grafiği, probe, animasyon: yok (Aşama 6). Hız/basınç konturu ve renk aralığı var.
- Wall shear stress, y+, CL/CD/Cp, kuvvet entegrasyonu: **v0.5'te eklendi** (yalnız duvar yüzeyi; probe/streamline hâlâ yok).
- Gerçek bir Pointwise SA çözümü bu ortamda **denenmedi** (kullanıcı mesh'i yok); doğrulama platformun kendi ürettiği ağlarla yapıldı.
