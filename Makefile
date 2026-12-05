SEASON ?= 2027
LEAGUES = wbb mbb

.PHONY: season refresh site serve test backtest

# fetch (cached) + lineups + stints + RAPM for both leagues, then rebuild the site data
season:
	for l in $(LEAGUES); do python3 run.py --league $$l --season $(SEASON); done
	python3 build_site.py --season $(SEASON)

# same, but re-download the season's raw data first (use during the season)
refresh:
	for l in $(LEAGUES); do python3 run.py --league $$l --season $(SEASON) --refresh; done
	python3 build_site.py --season $(SEASON)

site:
	python3 build_site.py

serve:
	python3 -m http.server 8000 -d site

backtest:
	cd src && for l in $(LEAGUES); do python3 -m hoops.backtest --league $$l --season $(SEASON) --cutoff $(CUTOFF); done

test:
	python3 -m pytest tests -q
