# iCinema architecture

**Value proposition:** Your next favorite movie, on any service. iCinema ranks movies across every streaming
app by how likely you are to love them.

## Screens
Home → Step 1 (Like a Few Movies) → Step 2 (Tailor Your Showroom) → Ready → Showroom
(Tonight's Show, Top Picks, Shows for You, More to Explore) · Saved · Seen · Profile
(Your Likes · Your Services · How It Works · Privacy).

## Code
| File | Job |
|---|---|
| `app.py` | Screens and Showroom building (rows, cards, Tonight's Show, search, Profile) |
| `src/actions.py` | What happens on each tap (likes, saves, skips, services, navigation) |
| `src/app_state.py` | Saving and restoring the profile in this browser |
| `src/ui/` | Cards, popups, styles (`styles.css`), shared pieces |
| `src/screens/` | Home and Ready pages |
| `src/recommender.py`, `src/cf_model.py`, `src/ltr.py`, `src/content_model.py`, `src/seq_model.py` | The picking models |
| `src/love.py` | Calibrated odds ("about 65% chance you'll love it") |
| `src/service_fit.py` | Service fit: which services carry your best matches |
| `src/mood.py` | Mood search (fan-tag TF-IDF, with the words fans use for each mood) |
| `src/claims.py`, `tools/claims_audit.py` | Every claim on screen tied to a result file |
| `training/` | Every model's test, each with its rule written before it runs |
| `tools/smoke_app.py` | Clicks through every screen before each push |

## Rules
- Every model is tested on held-out viewers against a simpler option; the rule is written before the test.
- Losses are reported in the README. Numbers on screen come from result files (claims audit).
- Every CSS rule is scoped to a named component (a test enforces it). One spacing scale: 8 · 16 · 24 · 32 · 48 px.
- Taps rerun only their own section (fragments), so the Showroom isn't rebuilt on every tap.
- Nothing personal is stored. Usage counts are optional; business counts carry no ID at all.
- Free and non-commercial today; commercial use needs TMDB/JustWatch and MovieLens licenses first.
