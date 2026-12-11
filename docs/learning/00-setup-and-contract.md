## Stage A: project setup and the shared contract

### What was built

1. **The skeleton.** A Python backend (FastAPI) and a TypeScript frontend (React, built with
   Vite). `start.bat` creates the Python environment, installs the exact package versions listed
   in `backend/requirements.txt`, builds the frontend and opens `http://localhost:8000`.
2. **The contract.** Before any model was written, every piece of data that moves between the
   parts of the app was defined in one place: `backend/pricelab/schema/`. That covers the input
   tables, simulator settings, every model result, and every request and response of the 37 API
   endpoints.
3. **Generated artefacts.** From those definitions a script generates the API reference
   (`docs/API.md`), a machine-readable description (`contract/openapi.json`) and the TypeScript
   types the frontend uses. A second script writes an example response for every endpoint
   (`contract/examples/`), and the frontend uses those as stand-in data until the real models
   exist.
4. **Shared infrastructure.** A background job runner (`jobs.py`), on-disk storage
   (`store.py`), and the Georgian holiday calendar (`retail_calendar/`).

### Why a contract first (the game-dev analogy)

In a multiplayer game, client and server teams agree on the network messages first: "a `Move`
packet has a player id, a position and a timestamp". After that both sides can be built at the
same time, and neither breaks the other. The contract here is the same idea. The frontend can be
built against example data while the statistics are still being written, because both sides agree
on the exact shape of, say, a `DriversResult`.

Three choices keep that agreement honest:

- **One source of truth.** The shapes are written once, as Python *pydantic* models. The
  TypeScript types are *generated* from them, so the two languages cannot drift apart.
- **Strict models.** An unknown field is an error, and so is `NaN`. A typo or a numerical bug
  fails loudly at the boundary instead of showing a blank chart.
- **Tests guard it.** `test_contract.py` checks that every example matches its model and that
  the generated files are up to date.

### Background jobs

Fitting a model on 146,000 rows, or re-simulating 100 markets, takes seconds to minutes. A web
request should not hang that long, so the work runs as a **job**: the browser asks for it to
start, gets a job id at once, and then asks "how far along is it?" about once a second until it
finishes. It is the same pattern as a loading screen that polls an asset loader. The work
function reports progress through a callback, and the same callback is how it learns that the
user pressed Cancel.

### The maths in Stage A: the date of Orthodox Easter

Easter moves every year, and Georgian retail has a holiday around it (Good Friday to Easter
Monday), so the calendar must compute it. Orthodox churches use the **Julian** calendar for the
date. **Meeus' algorithm** gives it from a few remainders:

```
a = year mod 4     b = year mod 7     c = year mod 19
d = (19c + 15) mod 30
e = (2a + 4b - d + 34) mod 7
month = (d + e + 114) div 31,  day = (d + e + 114) mod 31 + 1      (Julian date)
```

- `c` is the year's place in the 19-year **Metonic cycle**, after which the phases of the moon
  repeat on the same calendar dates.
- `d` counts the days from 21 March to the next full moon (the "Paschal full moon").
- `e` moves forward from that full moon to the next **Sunday**.

Today's (Gregorian) calendar runs ahead of the Julian one by `year div 100 - year div 400 - 2`
days, which is 13 days in 1900-2099. So for 2025 the algorithm gives 7 April (Julian), and
7 April + 13 days = **20 April 2025**, which is correct. The tests check eleven published dates,
and also that every result from 1900 to 2099 is a Sunday between 4 April and 8 May.

### How to explain this in an interview

> "I defined the data contract first, as pydantic models, and generated the TypeScript types and
> the API docs from it, so the frontend and the statistics could be built in parallel without
> drifting. Slow work runs as background jobs with progress and cancellation. Even the holiday
> calendar is tested: Orthodox Easter comes from Meeus' Julian algorithm plus the 13-day
> calendar shift, checked against published dates."
