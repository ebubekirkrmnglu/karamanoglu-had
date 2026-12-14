# KARAMANOĞLU HAD

2B, sürekli rejim, sıkıştırılamaz akış için Hesaplamalı Akışkanlar Dinamiği (HAD / CFD) uygulaması.
C++ çözücü çekirdeği ve Türkçe grafik arayüzden oluşur; arayüzdeki ayar adları ANSYS Fluent ile aynıdır.

**Türbülans modelleri:** Spalart-Allmaras, k-ε (Standard, RNG, Realizable), k-ω (Standard, SST)

> Uygulama geliştirme aşamasındadır. Eksikler sonraki sürümlerde giderilecektir.

---

## Kurulum

1. Sağdaki **Releases** bölümünden en son sürümün `.zip` dosyasını indirin.
2. ZIP'e sağ tıklayın → **Özellikler** → altta **"Engellemeyi kaldır"** kutusu varsa işaretleyin → **Tamam**.
3. ZIP'i bir klasöre çıkarın (sağ tık → **Tümünü ayıkla**). ZIP'in içinden doğrudan çalıştırmayın.
4. Çıkan klasördeki **`Baslat.bat`** dosyasına çift tıklayın.
   - İlk açılışta gerekli Python paketleri otomatik kurulur (internet gerekir, birkaç dakika sürer).
   - Sonraki açılışlar doğrudan arayüzü açar.

**Gereksinim:** Windows 10/11 ve [Python 3.10 – 3.13](https://www.python.org/downloads/)
(kurulumda **"Add python.exe to PATH"** kutusunu işaretleyin).

**Windows çözücüyü engellerse** ("Uygulama Denetimi ilkesi bu dosyayı engelledi"):
Windows Güvenliği → Uygulama ve tarayıcı denetimi → **Akıllı Uygulama Denetimi** ayarlarından engeli kaldırın.

---

## İlk analiz (kanat profili)

1. **Mesh** sekmesi → **Mesh aç…** → `.su2` formatında mesh dosyanızı seçin
   (Pointwise: *CAE → Select Solver → SU2*, *Set Dimension → 2D*).
   Mesh milimetre ile çizildiyse **ölçeği 0.001** yapın (kiriş ≈ 1 m görünmeli).
2. **Models** → Viscous Model seçin (ör. Spalart-Allmaras veya k-omega SST).
3. **Boundary Conditions** → her sınıra tip verin:
   - giriş: **Velocity Inlet** (hız + yön) veya **Pressure Far-Field**
   - üst / alt kenar: **Symmetry** veya **Pressure Far-Field** (wall değil)
   - çıkış: **Pressure Outlet** (Gauge Pressure = 0)
   - kanat yüzeyi: **Wall**
4. **Initialization** → Compute from = giriş sınırı → **Initialize**.
5. **Solver** → iterasyon sayısı (ör. 10000) → **Çalıştır**.
   Çözüm; residual'lar hedefin altına inip CL/CD sabitlenince kendiliğinden durur.
6. Sonuçlar: **Kuvvetler** (CL, CD, CM), **Yüzey** (Cp, Cf, y+),
   **Sonuçlar** (basınç / hız konturları, akım çizgileri, vektörler).
7. **File → Save project** ile ayarları, mesh'i ve çözümü tek dosyada saklayın.

Hazır bir örnek için: **File → Open case…** → `examples` klasöründeki bir `.cfdcase.json` dosyası → **Initialize** → **Çalıştır**.

---

## Hata bildirimi ve katkı

Karşılaştığınız hataları ve önerilerinizi **Issues** sekmesinden bildirebilirsiniz.
Mümkünse ekran görüntüsü ve `logs\son_hata.txt` dosyasını ekleyin.
Geliştirmeye katkı sunmak isteyenlere açıktır.

---

## Lisans

GPL-3.0 — bkz. `LICENSE`.

Bu uygulama **Ebubekir Karamanoğlu** tarafından geliştirilmiştir.
