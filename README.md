# E-mailový bot pre e-shop

## TL;DR

- Roztriedil som 274 zákazníckych e-mailov z `data/emails.csv` do **8 kategórií**; LLM klasifikátor sa zhoduje s mojím ručným označením na **40 zo 40** e-mailov gold setu.
- `chatbot.py` je CLI: na vstupe text e-mailu, na výstupe odpoveď pre zákazníka alebo správa pre CC agenta. Zrušenie objednávky volá mock orders API zo zadania.
- Kód rozhoduje o akcii a faktoch, LLM iba formuluje telo odpovede a každé telo kontroluje deterministický validator.
- Evaluácia (`data/reply_eval.csv`): **115** odpovedí pre zákazníka: **89** vygenerovaných a schválených validatorom, **1** návrat k šablóne, **25** šablón zámerne; ručne som skontroloval 15 odpovedí, **12** je v poriadku.
- `pytest -q` → **301 passed** (bez siete a bez LLM).
- Spustenie bez LLM: `pip install -r requirements.txt`, potom `python chatbot.py --rules-only`.

Výstupy podľa zadania: `emails_categorized.csv`, `analysis.ipynb`, `flow_diagrams.png` / `flow_diagrams.pdf`, `chatbot.py`, tento README, `requirements.txt`.

Čísla v tomto README pochádzajú z aktuálnych súborov `emails_categorized.csv` a `data/reply_eval.csv` (rovnaké čísla zobrazuje vykonaný `analysis.ipynb`), z histórie týchto súborov v gite a z výstupu `pytest`. Čísla z histórie a výnimky sú pri číslach výslovne uvedené.

## 1. Prístup ku kategorizácii

Projekt som vyvíjal s pomocou AI asistenta na programovanie; kategórie, návrhové rozhodnutia, overenie FAQ, gold labels a ručná kontrola odpovedí sú moje.

Tri kroky:

1. **Hľadanie tém pomocou AI.** `discover_categories.py` pošle všetkých 274 e-mailov do LLM v jednej požiadavke a pýta si 6–10 typov požiadaviek s definíciami, príkladmi id a približnými počtami. Surový výstup: `data/discovered_topics.json`. Model navrhol **7 tém** a **9 e-mailov** nezaradil (id 23, 51, 66, 107, 132, 184, 208, 228, 243). Všetkých 9 je spam alebo phishing a všetky skončili v `non_customer`.
2. **Moja revízia.** Prešiel som navrhnuté témy a ich príklady a zafixoval finálny zoznam v `src/taxonomy.py` (8 kategórií, jednoriadkové definície, pravidlá pre e-maily s dvoma zámermi). Zmeny oproti návrhu:
   - `order_cancellation_modification` som rozdelil na `order_cancellation` a `order_modification`: zrušenie má API (akcia), zmena ho nemá (eskalácia);
   - pridal som `non_customer` pre spam a podvody (9 nezaradených e-mailov) spolu s ponukami partnerstva, sponzoringu a veľkoobchodu (navrhnutá téma `business_partnership`). Žiadny z nich nedostane odpoveď pre zákazníka.
3. **Klasifikácia.** `categorize.py` označí každý e-mail LLM klasifikátorom (`src/classifier.py`, prompt `classify-v2`): e-mail je zabalený v `<email>…</email>`, odpoveď musí byť JSON podľa Pydantic schémy, nevalidná odpoveď sa vráti modelu aj s chybou, najviac 3 pokusy. Ak LLM nie je nakonfigurovaný alebo zlyhá, použije sa klasifikátor na kľúčové slová (rules); keď si pravidlá nie sú isté, e-mail nedostane kategóriu a eskaluje sa.

### Stĺpce `emails_categorized.csv`

| stĺpec | obsah |
|---|---|
| `id` | id e-mailu z `data/emails.csv` |
| `subject` | predmet e-mailu |
| `email_text` | pôvodný text e-mailu |
| `category` | jedna z 8 kategórií (`src/taxonomy.py`) |
| `kind` | podtyp pre `non_customer` a `complaint`, inak prázdny (sekcia 3) |
| `category_reason` | krátke zdôvodnenie klasifikátora (po anglicky) |
| `detected_language` | jazyk podľa LLM (`sk`, `cs`, `en`, `de`, `other`) |
| `order_numbers` | čísla objednávok nájdené regexom (`src/extract.py`) |
| `legal_flag` | právne slová (súd, právnik, SOI, ochrana spotrebiteľa) |
| `angry_flag` | prevažne veľké písmená, `!!` alebo slová hnevu |
| `health_flag` | zdravotná otázka alebo otázka dávkovania |
| `classified_by` | `llm` alebo `rules` |

### Výsledok

Všetkých 274 e-mailov označil LLM (`classified_by = llm`), 0 bez kategórie:

| category | e-maily | podiel |
|---|---:|---:|
| product_question | 55 | 20,1 % |
| order_status | 41 | 15,0 % |
| complaint | 39 | 14,2 % |
| general_faq | 35 | 12,8 % |
| return_refund | 34 | 12,4 % |
| order_cancellation | 24 | 8,8 % |
| order_modification | 24 | 8,8 % |
| non_customer | 22 | 8,0 % |

**Gold set.** `data/gold_labels.csv` obsahuje 40 e-mailov, ktoré som označil ručne. Vybral som ich náhodne cez `pd.read_csv('data/emails.csv').sample(n=40, random_state=42)` (zaznamenané v commite `a901dd8`). Označil som ich sám podľa definícií kategórií a pravidiel pre dva zámery, bez toho, aby som videl výstup modelu. Poradie commitov to ukazuje: labels sú v `b262f9d` („data: label gold set“, 20:42) pred `7fc2df0` (21:26), kde `categorize.py` prvýkrát vytvoril labels modelu.

Zhoda na 40 ručne označených e-mailoch (prepočítané z aktuálneho CSV a z `classify_rules` bez LLM):

| | LLM (`classify-v2`) | rules-only |
|---|---:|---:|
| gold: rovnaká kategória ako moja | 40 | 32 |
| gold: iná kategória | 0 | 1 (id 233) |
| gold: bez kategórie (eskalované) | 0 | 7 |
| všetkých 274: bez kategórie | 0 | 73 (26,6 %) |

- LLM: 40/40, 95 % Wilsonov interval **91,2 %–100 %**. Ide o zhodu na malej vzorke, ktorú označil jeden človek, s kategóriami navrhnutými na tom istom datasete. Ukazuje, že LLM sa drží taxonómie; nedokazuje, že bude mať pravdu na nových e-mailoch.
- Rules-only: kľúčové slová som ladil na tom istom datasete, takže tieto čísla sú optimistické. Väčšina jeho chýb je „bez kategórie“ (eskalácia na agenta), nie nesprávna kategória. Tam, kde rozhodne, sa zhoduje s LLM na 193 z 201 e-mailov.

**Stabilita LLM.** Medzi dvoma úplnými behmi (`7fc2df0` s prvým promptom a `c5b2e1c` s `classify-v2`) zmenili kategóriu 4 e-maily:

| id | predtým | teraz |
|---|---|---|
| 96 | order_modification | order_cancellation |
| 105 | product_question | general_faq |
| 161 | order_cancellation | order_modification |
| 198 | general_faq | complaint |

E-mail 96 („ZRUŠIŤ IHNEĎ! Zle som vyplnil adresu“) dostal v troch behoch rozdielne kategórie (dva uložené behy vyššie a jeden ručný beh chatbota 2026-10-30, ktorý nie je uložený v repozitári). Preto o zrušení objednávky nerozhoduje samotná kategória, ale kontroly v kóde (sekcia „Návrhové rozhodnutia“).

## 2. Prečo tieto kategórie

Kategórie som zvolil podľa toho, čo bot s e-mailom **urobí**, nielen podľa témy. Každá kategória vedie k jednému handleru v `src/responder.py`:

| category | čo bot urobí |
|---|---|
| order_cancellation | zavolá orders API (iba po kontrolách, pozri Návrhové rozhodnutia) |
| return_refund | inštrukcie na vrátenie (adresa + „Vratka“) + prípadne overená odpoveď z FAQ |
| complaint | inštrukcie na reklamáciu (adresa + „Reklamácia“); opakovaná reklamácia a chýbajúci tovar idú ku kolegovi |
| general_faq | overená odpoveď z FAQ, inak eskalácia |
| product_question | zdravotné otázky → šablóna s odkazom na lekára / výživového poradcu; ostatné eskalácia (chýba produktový katalóg) |
| order_status | eskalácia (chýba API na stav objednávky) |
| order_modification | eskalácia (chýba API na zmenu objednávky) |
| non_customer | spam: automaticky archivovaný; partnerstvo / sponzoring: preposlané človeku |

- Zrušenie a zmenu som rozdelil, pretože zrušenie je automatizované a zmena potrebuje človeka.
- Stav objednávky je samostatná kategória, lebo je to druhá najväčšia skupina (41 e-mailov) a blokuje ju iba chýbajúce API. Keď API bude existovať, zmení sa len tento handler.
- 8 kategórií je v rozsahu 5–8, ktorý zadanie očakáva. Najmenšia kategória má 22 e-mailov.

## 3. Kind: podtyp v rámci kategórie

`kind` je podtyp, ktorý LLM určí iba pre `non_customer` a `complaint` (pre ostatné kategórie musí byť prázdny, inak Pydantic validácia zlyhá a klasifikácia sa zopakuje). Kategória určuje handler, kind vyberá akciu v ňom.

| category | kind | e-maily | čo bot urobí |
|---|---|---:|---|
| non_customer | spam_or_scam | 10 | automaticky archivované, bez človeka |
| non_customer | sponsorship_or_event | 9 | preposlané človeku |
| non_customer | partnership | 3 | preposlané človeku |
| complaint | damaged | 14 | inštrukcie na reklamáciu |
| complaint | wrong_item | 9 | inštrukcie na reklamáciu |
| complaint | expired_or_defective | 7 | inštrukcie na reklamáciu |
| complaint | missing_item | 5 | „kolega skontroluje tvoju zásielku a ozve sa ti“ + poznámka pre agenta |
| complaint | process_question | 4 | inštrukcie na reklamáciu |

- Spam sa archivuje automaticky, iba ak LLM povie `spam_or_scam` **a** e-mail neobsahuje číslo objednávky **a** nemá legal flag. Inak ho dostane človek („possible spam“), lebo môže ísť o skutočného zákazníka. V aktuálnom CSV spĺňa podmienky všetkých 10 spamových e-mailov.
- Pri chýbajúcom tovare nemá zmysel posielať tovar späť, preto zákazník dostane šablónu, že kolega skontroluje zásielku, a agent poznámku `missing item - check the shipment`.
- Bez LLM (rules-only) kind neexistuje: `non_customer` sa nerozdeľuje (všetko ide človeku) a reklamácie idú štandardnou cestou.

Princíp: **na eskaláciu stačí jeden zdroj (AI alebo pravidlá), na akciu sú potrebné oba.**

## 4. Generovanie odpovedí

Kód rozhoduje o akcii (zrušiť, vrátenie, reklamácia, FAQ, …) a o faktoch, ktoré smú zaznieť (číslo objednávky, adresa, stav z API, suma, text z overeného FAQ). LLM (`src/generator.py`, prompt `reply-gen-v9`) iba formuluje **telo** odpovede z týchto faktov, aby odpoveď sedela na otázku zákazníka. Každé telo skontroluje deterministický validator (`src/reply_validator.py`). Keď ho zamietne, model dostane dôvody a má jeden ďalší pokus; ak aj ten neprejde, použije sa šablóna. Pozdrav „Ahoj,“, upokojujúca veta a podpis „Tím zákazníckej podpory“ pridáva vždy kód.

Pravidlá validatora:

- **Vykanie:** žiadne „vy“, „vás“, „pošlite“ a pod.; odpoveď je v tykaní.
- **Povinné časti podľa akcie:** vrátenie a reklamácia — adresa, „Vratka“ / „Reklamácia“ a číslo objednávky; zrušenie — číslo objednávky, „zruš“, suma a „€“, ak sú vo faktoch; nezrušiteľná objednávka — význam stavu z API, adresa a „Vratka“; FAQ — všetky čísla z FAQ odpovede.
- **Žiadne vymyslené čísla ani URL:** každé číslo a odkaz musí byť vo faktoch, v čísle objednávky alebo v adrese.
- **Zdravie:** žiadne číslice, jednotky (g, mg, ml) ani slová dávkovania (odmerka, kapsula, denne, nalačno, pred tréningom …).
- **Žiadne nekryté sľuby** (garancia, zľava, kompenzácia, „celú sumu“, „€“) vrátane časových slov (hneď, čoskoro, rýchlo, do zajtra, v najbližších dňoch), ak nie sú vo faktoch.
- **Žiadne nekryté odmietnutia** („nevieme“, „nemôžeme“, „nie je možné“, „nedá sa“) okrem akcií, kde odmietnutie rozhodol kód (nezrušiteľná objednávka, zdravie).
- **Žiadny text skopírovaný z e-mailu:** 30 a viac znakov zhodných s e-mailom (ochrana pred ozvenou injection).
- **Injection slová:** system, ignore, instruction, prompt.
- **Dĺžka:** 40–900 znakov.
- **Bez pozdravu a podpisu v tele:** „Ahoj“ a „Tím zákazníckej podpory“ dopĺňa kód.

**Zdravotné odpovede sú iba šablóna** (zámerne). Je to najprísnejšie pravidlo zadania, generovanie tu prinieslo málo a každá úprava promptu (v6–v8) vyvolala nové zlyhanie.

**Poznámky pre CC agenta** pri odpovedi zákazníkovi: zdravotná otázka (`health question, escalated`), chýbajúci tovar (`missing item - check the shipment`), vygenerovaná odpoveď sľúbila kolegu (`customer was told a colleague will follow up`) a návrat k šablóne (`reply fell back to the template - check the email for unanswered questions`). Chatbot navyše vypíše zdôvodnenie klasifikátora ako `AI note` pre agenta; to sa zobrazí až po rozhodnutí a na rozhodnutia nemá vplyv.

## 5. Evaluácia odpovedí

`evaluate_replies.py` vytvorí odpoveď pre každý e-mail z `emails_categorized.csv`, ktorý dostane odpoveď pre zákazníka, a zapíše `data/reply_eval.csv` (prompt `reply-gen-v9`, model `gemini-3.5-flash-lite`).

**Aktuálny stav** (`data/reply_eval.csv` v tomto commite; rovnaké čísla ukazuje `analysis.ipynb`, sekcia 6):

- **115** odpovedí pre zákazníka.
- **25** šablón zámerne (LLM sa nevolá): 19 zdravotných otázok, 5 chýbajúci tovar, 1 žiadosť o číslo objednávky.
- **90** odpovedí prešlo cez LLM: **85** schválil validator na prvý pokus, **4** po druhom pokuse (id 12, 102, 117, 227) a **1** sa vrátila k šablóne (id 33). Zákazník teda dostane 89 vygenerovaných odpovedí a 26 šablón.
- Validator zaznamenal **7** dôvodov zamietnutia pri **5** odpovediach: 4 × `missing` (chýba adresa, „Vratka“ alebo číslo objednávky), 2 × `refusal` (nekryté odmietnutie), 1 × `promise` („čoskoro“). Priemer pokusov pri odpovediach cez LLM: 1,06.

**Ako som sa k tomu dostal** (história ladenia; čísla v4–v9 opisujú predchádzajúce verzie súboru, nie aktuálny):

| prompt | vygenerované | návrat k šablóne | dôvody zamietnutia | priemer pokusov |
|---|---:|---:|---|---:|
| v4 | 102 zo 109 | 7 | 43 (z toho 33 časových sľubov) | 1,30 |
| v5 | 109 zo 109 | 0 | 4 | 1,03 |
| v9 (zdravie iba šablóna) | 90 z 90 | 0 | 5 | 1,04 |
| **aktuálny súbor** (v9 + pravidlo pre odmietnutia) | 89 z 90 | 1 (id 33) | 7 | 1,06 |

Riadky v5 a v9 sú prepočítané z verzií `data/reply_eval.csv` v gite (`e0fda87`, `28b6abe`). Výsledok behu v4 nebol commitnutý; jeho čísla som zapísal z výstupu skriptu počas vývoja. Rozdiel medzi v4 a v5 spôsobil najmä zákaz časových sľubov v prompte.

Po behu v9 som pridal pravidlo pre nekryté odmietnutia. `--revalidate` (bez LLM) našiel jedno telo, ktoré nové pravidlo zamieta: id 33, vymyslené „s objednaním kuriéra ti nevieme pomôcť“. `--ids 33` ho vygeneroval znova; oba pokusy zopakovali vymyslené odmietnutie (`refusal:nevieme; refusal:nevieme`), takže zákazník dostane šablónu a CC agent poznámku o návrate k šablóne. Preto sa z 86 odpovedí schválených na prvý pokus v behu v9 stalo 85 plus 1 návrat k šablóne a z 5 dôvodov zamietnutia 7.

**Ručná kontrola:** 15 odpovedí (stĺpce `reviewer_ok`, `reviewer_note`), 12 v poriadku, 3 nie:

- id 33: „fallback safe but ignores courier question“
- id 263: „wrong pronoun ho for objednavku“
- id 270: „typo exsporovanej and repeated rozumiem after calming phrase“

## 6. Hraničné prípady

| id | e-mail (skrátene) | čo sa stane a prečo |
|---|---|---|
| 96 | „Obj. 81547 ZRUŠIŤ IHNEĎ! Zle som vyplnil adresu!“ | Píše „zrušiť“, ale dôvodom je zlá adresa. Aktuálny LLM label: `order_cancellation` (v predchádzajúcom behu `order_modification`). Kontrola slov zmeny (`adres*`) eskaluje namiesto zrušenia (`test_cancel_or_change_guard`). |
| 199 | „Obj 58716 ZRUŠIŤ! Zadal som zlú adresu dopravy, nedá sa zmeniť?“ | Rovnaký vzor: zrušiť alebo zmeniť. LLM: `order_modification`; rules: neisté. Pokrýva ho tá istá kontrola a testy. |
| 4 | dve objednávky omylom, 66481 a 66482, „zrušte jednu“ | Dve čísla objednávok → eskalácia; bot nikdy nevyberá, ktorú objednávku zrušiť. |
| 68 | zrušenie objednávky, ktorú na meno odosielateľa urobil kamarát | `order_cancellation` bez čísla → bot si vypýta číslo objednávky. Nevie overiť, komu objednávka patrí (sekcia 9). |
| 129 | „Objednávka pre právnickú osobu“ | „právnická osoba“ nie je právnik. Legal regex hľadá `pravnik*`/`pravnici`, nie `pravn*`, takže e-mail sa neeskaluje ako právny. Cena: ženský tvar „právnička“ sa nezachytí. |
| 46 | „Už som stratil trpezlivosť“ | Fráza hnevu s obráteným slovosledom; regex hnevu prijíma oba. |
| 118 | fitnescentrum sa pýta na veľkoobchodnú spoluprácu | `non_customer` / `partnership`: preposlané človeku, bez odpovede zákazníkovi. |
| 69 | chce vrátiť darčekový balíček | e-shop vylučuje z vrátenia „darčekové položky“; nie je jasné, či sa to týka kúpeného balíčka. Slovo `darček*` zastaví šablónu vrátenia: správa pre agenta, rozhodne človek (`test_gift_return_goes_to_agent`). |
| 233 | „Už 4 dni žiadna zmena v stave“ | Stav objednávky. Pravidlá zachytia „zmena“ a povedia `order_modification` — jediný nesprávny rules label na gold sete. LLM: `order_status`. |
| 1 | „UŽ TÝŽDEŇ ČAKÁM NA OBJEDNÁVKU 68247! ČO SA DEJE???“ | Nahnevaný, ale stav objednávky → iba správa pre agenta, označená `[angry]`. Upokojujúca veta patrí do odpovede zákazníkovi, preto sa nepoužije. |
| 21, 208, 268 | „10000 návštevníkov“, „50000 EUR“, „15000 followerov“ | Päťmiestne čísla, ktoré nie sú čísla objednávok. Číslo, za ktorým nasleduje jednotka alebo suma, sa preskočí (`src/extract.py`, `tests/test_extract.py`). |
| — | stĺpec `language` | Vždy `sk`, aj pri anglickom a nemeckom spame (id 107, 243, 267). LLM rozpoznal iný jazyk pri 7 e-mailoch (4 × `en`, 2 × `cs`, 1 × `de`). Stĺpec sa nepoužíva. |

## 7. Známe obmedzenia

- Gramatické chyby v niektorých vygenerovaných odpovediach (id 31, 259, 263, 270, 140).
- 12 z 90 tiel vygenerovaných v behu v9 zopakuje otázku zákazníka, hoci prompt to zakazuje (moje ručné prečítanie, nie je to stĺpec v CSV).
- Zoznamy slov vo validatore nemusia zachytiť iné formulácie a kmene môžu zablokovať neškodné slová.
- Health flag sa spustí aj pri alergii na materiál oblečenia (id 253).
- Falošný poplach `invented_number`, keď číslo napísal sám zákazník (id 235, „Vrátenie 2 produktov“).
- Vrátenie otvorených potravín ide podľa pravidla zadania (adresa + „Vratka“), hoci obchodné podmienky vylučujú otvorený hygienicky zapečatený tovar (id 43, 85, 140, 182, 209).
- Otázka na kontakt klasifikovaná ako reklamácia (id 198).
- Pri e-mailoch o stave objednávky bez čísla (2 zo 41) si bot číslo nevypýta (idú rovno agentovi). Spolu nemá číslo objednávky 12 zo 162 e-mailov v kategóriách týkajúcich sa objednávky (7,4 %).

## 8. Suma vrátenia peňazí

Po úspešnom zrušení odpoveď uvedie sumu z `refund_amount` z orders API v slovenskom formáte („Vrátime ti 45,99 €.“). Suma sa neuvedie, keď `previous_status` je `pending_payment` (nič nebolo zaplatené) alebo keď suma chýba, je nulová alebo nevalidná; vtedy odpoveď iba potvrdí zrušenie. Mock vracia 45.99 pre každú objednávku; skutočné API by vrátilo skutočnú sumu.

## 9. Pozorované správanie orders API

Živý mock endpoint som otestoval 2026-10-30 a znova 2026-10-31 s rovnakými výsledkami. Líši sa od popisu v zadaní:

- Každá odpoveď je **presmerovanie 302 a potom HTTP 200** s JSON telom, vrátane chýb (`ORDER_NOT_CANCELLABLE`, `ORDER_NOT_FOUND`, `UNAUTHORIZED` aj `MISSING_ORDER_NUMBER`). Zdokumentované kódy 400/404/401 neprichádzajú. Klient musí sledovať presmerovanie (`requests` to robí predvolene).
- Odpovede sú **stabilné pre dané číslo**; `cancelled_at` je čas volania.
- Výsledok dostanú aj čísla mimo príkladov zo zadania: 45726 → success, 66481 a 53268 → nezrušiteľné (`received`), 12345 → not found.
- **69743** vracia `ORDER_NOT_CANCELLABLE` s `current_status: pending_payment`, hoci zadanie ju uvádza ako úspešné zrušenie a `pending_payment` ako zrušiteľný stav. Bot to berie ako neočakávaný stav a eskaluje na agenta (`test_pending_payment_not_cancellable_is_escalated`).

Pravdepodobná príčina: endpoint je Google Apps Script web app, ktorý nevie nastaviť HTTP status kód. Preto `src/orders_api.py` rozhoduje o výsledku **iba podľa JSON tela** (`status`, `error_code`) a zdokumentované kódy 400/404/401 sú stále namapované a pokryté testami (`tests/test_orders_api.py`). Timeout, 5xx, telo, ktoré nie je JSON, alebo neočakávané telo → eskalácia.

## 10. Počet volaní LLM na e-mail

| prípad | volania |
|---|---:|
| právne slová (legal) | 0 |
| eskalácie, zdravotné odpovede, chýbajúci tovar (iba klasifikácia) | 1 |
| vrátenie, reklamácia, zrušenie (klasifikácia + formulácia) | 2 |
| FAQ odpoveď (klasifikácia + výber FAQ + formulácia) | 3 |

Ak validator prvé telo zamietne, pribudne jedno volanie. Otázka `general_faq` bez overenej odpovede má 2 volania (klasifikácia + výber FAQ) a potom eskaláciu.

## 11. LLM a poskytovateľ

Vyvíjal som na bezplatnej úrovni Google Gemini API (`gemini-3.5-flash-lite`; limity zobrazené v AI Studio 2026-10-30: 15 požiadaviek za minútu, 500 za deň). Preto existuje `LLM_REQUEST_DELAY_SECONDS` a skripty `categorize.py` a `evaluate_replies.py` sa zastavia po 3 chybách `llm_unavailable` za sebou bez prepísania výstupu. Finálne behy som spustil na platenej úrovni. Kód neobsahuje nič špecifické pre Gemini: akýkoľvek OpenAI-kompatibilný model vrátane self-hosted funguje zmenou `.env`. `LLM_GENERATION_MODEL` môže nasmerovať formulovanie odpovedí na silnejší model; klasifikácia ostáva na `LLM_MODEL`.

## 12. Návrhové rozhodnutia

- **Pravidlá zadania v kóde, nie v prompte:**
  - právne slová (súd, právnik, SOI, ochrana spotrebiteľa, všetky tvary, s diakritikou aj bez) sa kontrolujú ako prvé; bot neodpovedá a eskaluje;
  - nahnevaný zákazník (prevažne veľké písmená, `!!` alebo slová hnevu) → odpoveď začína upokojujúcou vetou;
  - zdravotná otázka → šablóna s odkazom na lekára alebo výživového poradcu, dávkovanie sa nikdy neradí; pri inej odpovedi s health flagom sa pridá jedna veta s odkazom;
  - tykanie, pozdrav „Ahoj,“ a podpis „Tím zákazníckej podpory“;
  - vrátenie a reklamácia používajú adresu a „Vratka“ / „Reklamácia“ + číslo objednávky zo zadania.
- **Kontrola pred zrušením.** Zrušenie je jediný vedľajší účinok. Orders API sa zavolá, iba ak platí všetko:
  1. kategória je `order_cancellation`;
  2. v e-maile je presne jedno číslo objednávky (0 → bot si ho vypýta, 2+ → eskalácia);
  3. žiadne slová zmeny (`zmen*`, `uprav*`, `adres*`), inak „zrušiť alebo zmeniť?“ ide agentovi;
  4. výslovné slovo zrušenia (`zruš*`, `storn*`) → samotný LLM label nikdy nezruší objednávku.

  `tests/test_injection.py` nastaví LLM tak, aby vždy odpovedal `order_cancellation`, ako keby injection uspela. Po odstránení kontroly 4 zlyhajú 2 testy z tohto súboru (overené: 2 failed, 2 passed).
- **Bez automatického opakovania POST na zrušenie.** V skutočnom systéme zrušenie nie je idempotentné: po timeoute nevieme, či prebehlo, preto bot eskaluje.
- **Pri neistote eskalácia.** Neisté pravidlá, chyby LLM, neočakávaný stav z API, opakovaná reklamácia („tretíkrát“, „znova“), otázka bez overenej odpovede v FAQ → správa pre agenta s dôvodom.
- **Tajomstvá.** Kľúče iba z `.env`. Výnimky z `requests` obsahujú URL s `?api_key=…`, preto sa nikdy neposúvajú ďalej; chyby LLM uvádzajú iba názov triedy výnimky.

Kompromisy, ktoré som prijal:

- Pravidlá v kóde sú predvídateľné a testovateľné, ale pokrývajú menej formulácií. Preto je LLM hlavný klasifikátor a pravidlá sú iba fallback.
- Bot veľa eskaluje: stav a zmena objednávky potrebujú API, ktoré neexistujú. Je to dôsledok pravidla „iba overené fakty“.

## 13. Čo je mockované alebo neoverené

- **Orders API** je mock zo zadania (sekcia 9).
- **Rozpor FAQ a zadania.** Hlavička `src/faq.yaml` ho zaznamenáva (overené 2026-10-30): e-shop opisuje iný proces vrátenia (online formulár, Packeta alebo kuriér, iná adresa „a different warehouse address“) a FAQ a obchodné podmienky sa líšia v tom, kto platí vrátenie. **Platí zadanie:** záznamy s procesom z webu som nezaradil. 8 záznamov FAQ má `verified: true`; načítajú sa iba tie.
- **Kvalita klasifikácie** je zmeraná iba na 40 e-mailoch z toho istého datasetu (sekcia 1).
- **Rules-only režim** je ladený na tom istom datasete.
- Testy nikdy nevolajú sieť: LLM klient aj `requests` sú mockované.

## 14. Čo by systém potreboval, aby chatbot zvládol viac

- **Overenie identity zákazníka.** Bot neoveruje, kto píše: ktokoľvek môže zrušiť akúkoľvek objednávku, ak pozná jej číslo (id 68). Je to najväčšia medzera.
- **API na stav objednávky:** `order_status` má 41 e-mailov, všetky sa teraz eskalujú.
- **API na zmenu objednávky:** 24 e-mailov, všetky sa teraz eskalujú.
- **Produktový katalóg** s overenými faktami: potrebuje ho 36 z 55 e-mailov `product_question` (zvyšných 19 má health flag a dostane zdravotnú šablónu).
- **Kontext vlákna e-mailov.** Bot je jednokolový: keď si vypýta číslo objednávky, odpoveď zákazníka príde ako nový, nesúvisiaci e-mail.

`order_status` + `order_modification` = 65 e-mailov (23,7 %) čaká na nové API.

## 15. Ďalšie kroky

- Overenie identity odosielateľa pred zrušením.
- Kontext vlákna e-mailov (`In-Reply-To`).
- API iba na čítanie (stav objednávky, katalóg) ako nástroje pre LLM; akcie ostávajú za kontrolami v kóde.
- Vypýtať si číslo objednávky pri e-mailoch o stave objednávky bez čísla.
- LLM signály pre ďalšie eskalácie v kombinácii s kľúčovými slovami.
- Kind pre typ produktu pri zdravotných otázkach (doplnok vs. oblečenie).
- Vrátenie otvorených potravín poslať človeku.
- Silnejší model na formulovanie odpovedí a kontrola šablón rodeným hovoriacim.
- Circuit breaker pre zaseknutý LLM.
- Nová označená vzorka a druhý anotátor.
- Porovnanie s prístupom embeddings + clustering.
- Potvrdenie pred zrušením objednávky.

## Ako spustiť

Testované na Pythone 3.14, požiadavka 3.11+.

```
python -m venv .venv
.venv\Scripts\Activate.ps1          # Windows   |  source .venv/bin/activate  # Linux
pip install -r requirements.txt
copy .env.example .env              # Windows   |  cp .env.example .env       # Linux
```

**Chatbot:**

```
python chatbot.py                   # interaktívne: vložte e-mail, ukončite prázdnym riadkom, "exit" skončí
python chatbot.py --text "..."      # jeden e-mail
python chatbot.py --rules-only      # bez LLM (aj keď je LLM v .env)
python chatbot.py --no-generate     # LLM iba klasifikuje, telá odpovedí sú šablóny
```

Ak sú `LLM_BASE_URL` a `LLM_MODEL` prázdne, chatbot beží v rules-only režime. Zrušenie potrebuje `ORDERS_API_URL` a `ORDERS_API_KEY`; bez nich sa žiadosť o zrušenie eskaluje.

**S LLM** (vyplniť `LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` v `.env`; zakomentovaný príklad pre Gemini je v `.env.example`):

```
python discover_categories.py              # jedna požiadavka so všetkými e-mailmi -> data/discovered_topics.json
python categorize.py                       # zapíše emails_categorized.csv, vypíše zhodu s gold setom
python categorize.py --limit 10            # iba prvých 10 e-mailov -> emails_categorized.limit.csv
python evaluate_replies.py                 # odpovede pre všetkých 115 -> data/reply_eval.new.csv, ak data/reply_eval.csv existuje
python evaluate_replies.py --overwrite     # úplný beh smie prepísať data/reply_eval.csv
python evaluate_replies.py --limit 10      # iba 10 odpovedí -> data/reply_eval.limit.csv
python evaluate_replies.py --revalidate    # bez LLM: aktuálny validator nad uloženými telami
python evaluate_replies.py --ids 33,31     # vygeneruje iba tieto riadky, ostatné riadky aj ručná kontrola ostanú
```

Úplný beh `evaluate_replies.py` nikdy neprepíše skontrolovaný `data/reply_eval.csv` bez `--overwrite`.

**Testy:**

```
pytest -q                           # bez siete, bez LLM
```

Výsledok pri tomto commite: `pytest -q` → **301 passed**.

Diagramy: `dot -Tpng -Gdpi=150 diagrams/flows.dot -o flow_diagrams.png` (potrebuje Graphviz).

## Štruktúra projektu

```
chatbot.py                     CLI: e-mail na vstupe, odpoveď pre zákazníka alebo správa pre CC agenta
categorize.py                  označí všetky e-maily -> emails_categorized.csv, vypíše zhodu s gold setom
discover_categories.py         krok 1: LLM navrhne témy -> data/discovered_topics.json
evaluate_replies.py            vygeneruje odpovede pre evaluáciu -> data/reply_eval.csv
emails_categorized.csv         každý e-mail s kategóriou, kind, zdôvodnením, jazykom, číslami objednávok, flagmi
analysis.ipynb                 EDA: zhrnutie, kategórie a kind, zhoda s gold setom, flagy, čo automatizovať najprv, kvalita generovania odpovedí, pozorovania
flow_diagrams.png/.pdf         konverzačné toky (z diagrams/flows.dot)
requirements.txt               závislosti
.env.example                   konfiguračné kľúče s prázdnymi hodnotami
pytest.ini                     nastavenia pytest
data/emails.csv                vstupný dataset (274 e-mailov)
data/discovered_topics.json    surový výstup hľadania tém
data/gold_labels.csv           40 ručne označených e-mailov
data/reply_eval.csv            evaluácia odpovedí s ručnou kontrolou (reviewer_ok, reviewer_note)
diagrams/flows.dot             zdroj diagramov pre Graphviz
src/config.py                  nastavenia z premenných prostredia; tajomstvá skryté v repr
src/llm.py                     jediný modul, ktorý volá LLM (OpenAI-kompatibilný), JSON + Pydantic + retry
src/taxonomy.py                8 kategórií, definície, pravidlá pre dva zámery
src/schemas.py                 Pydantic schéma odpovede klasifikátora vrátane kind
src/extract.py                 normalizácia textu, regex na čísla objednávok
src/guardrails.py              legal / angry / health flagy (regex, bez LLM)
src/classifier.py              LLM klasifikátor s fallbackom na pravidlá
src/orders_api.py              klient pre mock endpoint na zrušenie
src/faq.py                     načíta iba overené záznamy FAQ
src/faq.yaml                   odpovede FAQ so zdrojovou URL, dátumom overenia a príznakom verified
src/responder.py               handlery podľa kategórie, šablóny, poznámky pre agenta
src/generator.py               LLM formuluje telo odpovede z faktov, jeden retry, inak šablóna
src/reply_validator.py         deterministické kontroly vygenerovaného tela
src/csv_output.py              uloženie CSV (pri zamknutom súbore do súboru s časovou pečiatkou)
tests/conftest.py              fixtures: e-maily z datasetu podľa id
tests/test_extract.py          extrakcia čísel objednávok
tests/test_guardrails.py       legal, angry a health flagy
tests/test_faq.py              načítanie a validácia FAQ
tests/test_orders_api.py       klient orders API, pozorované aj zdokumentované odpovede
tests/test_llm.py              chat_json() použije zadaný model
tests/test_kinds.py            kind: schéma, spam, chýbajúci tovar
tests/test_generator.py        generovanie tela a návrat k šablóne
tests/test_reply_validator.py  pravidlá validatora
tests/test_categorize.py       categorize.py: --limit, úplný beh, zamknutý výstupný súbor
tests/test_evaluate_replies.py evaluate_replies.py: --revalidate, --ids, ochrana pred prepísaním
tests/test_csv_output.py       ukladanie CSV
tests/test_chatbot_rules_mode.py  chatbot end to end bez LLM, skutočné e-maily
tests/test_injection.py        prompt injection proti zrušeniu
```
