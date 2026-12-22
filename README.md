# BIST 100 Hibrit Momentum — Telegram Sinyal Botu

Borsa İstanbul (`BIST 100`) hisseleri için **2021–2026** backtestleri ile doğrulanmış, **GitHub Actions** üzerinde sunucusuz ve ücretsiz çalışan günlük Telegram `AL / SAT / DEFANSİF MOD` sinyal botu.

## Karar Metodu (4 Katmanlı Kurumsal Momentum)
1. **Piyasa Rejim Filtresi (`XU100` / `EMA100`, 3 Gün Onay):** Endeks 3 gün üst üste `EMA(100)` altında kapanırsa **Defansif Mod (Nakit / PPF)** sinyali vererek açık pozisyonları kapatır; 3 gün üst üste üzerine çıkınca **Hisse Modu** açılır.
2. **Temel Kalite & Likidite Süzgeci:** BIST 100 içinde hacmi en düşük %25’lik dilim ile zarar eden veya aşırı değerli hisseler (`F/K > 45`, `PD/DD > 12`, `ROE <= 0`, `Net Kâr Marjı <= 0`) elenir.
3. **Risk-Düzeltmeli Momentum Sıralaması:** Son 5 gün hariç 3 ve 6 aylık getirinin 60 günlük volatiliteye bölünmesiyle en kaliteli trend liderleri sıralanır (`Kapanış > EMA100`, `60g Getiri > 0`, `RSI < 78`).
4. **Sıralama Tamponu & Günlük Stop:** Her 20 işlem gününde bir **İlk 6 hisse AL**, eldeki hisseler sadece **İlk 18 dışına düşerse** veya günlük kapanışta **`EMA(100) × 0.97`** altına inerse **SAT / STOP**.

---

## Kurulum (5 Dakika)

### 1. Telegram Bot Oluşturma (`TELEGRAM_BOT_TOKEN` & `TELEGRAM_CHAT_ID`)
1. Telegram’da **@BotFather**’a `/newbot` yazıp botunuzu oluşturun ve size verdiği **HTTP API Token** değerini kopyalayın (`TELEGRAM_BOT_TOKEN`).
2. Oluşturduğunuz bota Telegram’dan `/start` veya `merhaba` yazın.
3. Ardından **@userinfobot** (veya `https://api.telegram.org/bot<TOKEN>/getUpdates`) üzerinden kendi sayısal **Chat ID** bilginizi alın (`TELEGRAM_CHAT_ID`).

### 2. GitHub Repository Secrets Ekleme
GitHub reponuzda **Settings → Secrets and variables → Actions → New repository secret** bölümüne şu iki gizli anahtarı ekleyin:
* `TELEGRAM_BOT_TOKEN`: BotFather’dan aldığınız token
* `TELEGRAM_CHAT_ID`: Kendi Telegram Chat ID’niz

*(Opsiyonel)* **Variables** sekmesine `NOTIFY_MODE` ekleyip `signals_only` yaparsanız bot yalnızca `AL/SAT/REJİM DEĞİŞİMİ` günleri ve Cuma kapanışlarında mesaj atar (varsayılan `always` her iş günü kısa özet gönderir).

### 3. İlk Testi Çalıştırma
GitHub reponuzda **Actions → BIST 100 Daily Telegram Signal Bot → Run workflow** butonuna tıklayarak ilk sinyali hemen Telegram’ınıza gönderebilirsiniz. Otomatik zamanlayıcı her iş günü **18:30 (TSİ)** çalışır.

## Lokal Test
```bash
uv sync
uv run python scripts/run_daily_signal.py --dry-run
```
