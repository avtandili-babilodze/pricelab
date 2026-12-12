# PriceLab demo: a three-minute screen recording

The goal is one take of about three minutes that shows four things: every number has an
uncertainty range, the Monte Carlo proof, the best price, and the AI explanation. Speak in short,
plain sentences. Let each screen settle for a second before you talk about it.

## Before you record

1. Start the app: `start.bat` (or `./start.sh`). Wait until <http://localhost:8000> shows
   "Backend online".
2. **Data sources → Simulate**: keep the defaults (seed 42) and create the market.
3. On that dataset, run **Drivers**, **Validation**, **Accuracy** and **Competitor forecast**
   once, so the recording never waits. Drivers takes seconds; the Monte Carlo study on the
   Validation page takes about a minute.
4. Also load the real sample (**Data sources → Sample**) and run Drivers on it, if you want the
   optional real-data moment at 2:40.
5. AI: make sure credentials are set (`ant auth login`, or `ANTHROPIC_API_KEY` in `.env`).
   Explanations are cached by page, numbers, language and model. If you rehearse the AI step in
   English, record it in Georgian (or the other way round) so the recording shows a real call.
6. Browser window about 1440 × 900, zoom 100%, bookmarks bar hidden. On Windows, Xbox Game Bar
   (Win + Alt + R) or OBS records the screen. Close notifications.
7. Have the dataset switched back to the simulated market and the **Overview** page open.

The numbers you will see depend on the dataset. Read them from the screen; the ones in brackets
below are what the default study produced, for reference.

## Script

| Time | Screen and action | What to say |
|---|---|---|
| 0:00 | **Overview** of the simulated market. Point at the "Simulated data" badge. | "This is PriceLab. It measures how my price, my discounts, competitors' prices and stockouts, holidays and my own stock drive sales. This is a simulated electronics market: two years, 200 products, four competitors. Because I simulated it, I know the true answers, and every screen says the data is simulated." |
| 0:15 | Scroll the price history chart: our price against competitors, discount bands, holiday bands. | "Here is one product's price against its competitors, with discount periods and holidays. Shops discount before Black Friday and New Year, exactly when demand is high anyway. That is the first trap for a naive model." |
| 0:30 | **Drivers**. Show the forest plot. Toggle **Naive (M0, M1)**, then **Corrected (M2 to M4)**. Point at a diamond. | "This is what moves sales. Each dot is an estimated price elasticity, and the whisker is its 95% interval. I never show a number without its range. The diamond is the true value. The naive models sit away from the truth. The corrected ones handle stockouts and prices that react to demand, and their intervals cover it." |
| 0:55 | **Validation**. Show the checks, then the Monte Carlo coverage glyphs. | "One market is one draw, so here is the real proof. I re-simulated 100 markets per scenario and refitted every model, like checking a game's payout rate with millions of rounds. When stockouts hide demand, the corrected model is off by about 1% and its 95% intervals contain the truth about 92% of the time [1.2%, 92.3%]. When prices react to demand, only the cost-instrument model works [0.9%, 94.5%]. The naive model is off by about 80% and never covers the truth." |
| 1:25 | **What-if**. Pick a product. Drag the price slider down about 10%. | "What happens if I cut this price by 10% next week? Expected demand and sales go up, capped by the stock I have, and so does the chance of selling out. The change has its own interval. It is computed with the same parameter draws for both sides, so the uncertainty they share cancels." |
| 1:50 | **Best price**. Show the profit curve and band, the recommended price and range, the closed-form check. | "Which price earns the most? The line is expected profit at each price, and the band is its 95% range. The blue wash is where the best price falls across the parameter draws. For a constant elasticity, calculus gives the optimum: cost times epsilon over one plus epsilon. The page prints it as a check. Guardrails stop the search at plus or minus 20% of today's price and never below cost, and it warns when a price was never seen in the data." |
| 2:15 | Click **Explain with AI**. Show the cost estimate, pick English or Georgian, generate. | "An optional button asks Claude to explain this page in plain English or in Georgian. It only sees a numbers-only summary, never the raw data, and it must mention the uncertainty. The panel shows an upper-bound estimate first. A real call costs about four cents, and clicking again is free because the answer is cached." |
| 2:40 | Optional: **Accuracy**, then switch the dataset to the real sample and open **Drivers**. | "The app also checks itself on held-out weeks: the regression against LightGBM and a seasonal baseline. And it runs on real data: this is a public grocery dataset from China, not electronics. It has no competitor prices, and the app says so." |
| 2:55 | Back to **Overview** or the README on GitHub. | "Everything runs locally, with one command. The code, the tests and the Monte Carlo results are on GitHub." |

## If something goes wrong on camera

- A job is still running: say "this runs as a background job with progress", and cut to the next
  screen.
- The AI call fails or no key is set: the button explains why. Say "it is optional; the app works
  the same without it" and move on.
- A slider answer takes a moment: the previous answer stays on screen, faded, until the new one
  arrives. Just wait.

## After recording

- Trim dead time at the start and end. Keep it under 3:10.
- Add captions if you can; many people watch without sound.
- Export at 1080p. A GIF of the 0:30-1:25 section (Drivers and Validation) works well at the top
  of the README.
