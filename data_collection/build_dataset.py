from nba_api.stats.endpoints import PlayerAwards, LeagueDashTeamStats, CommonTeamRoster
import pandas as pd
import time
import requests
import random
import json

# monkey patch because nba.stats was blocking scrape requests (no longer needed since patch 1.11.4)
'''
NBA_STATS_HEADERS = {
    "Accept": "application/json, text/plain, */*",
    "Accept-Encoding": "gzip, deflate, br",
    "Accept-Language": "en-US,en;q=0.9",
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "Host": "stats.nba.com",
    "Origin": "https://www.nba.com",
    "Pragma": "no-cache",
    "Referer": "https://www.nba.com/",
    "Sec-Ch-Ua": '"Google Chrome";v="131", "Chromium";v="131", "Not_A Brand";v="24"',
    "Sec-Ch-Ua-Mobile": "?0",
    "Sec-Ch-Ua-Platform": '"Windows"',
    "Sec-Fetch-Dest": "empty",
    "Sec-Fetch-Mode": "cors",
    "Sec-Fetch-Site": "same-site",
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/131.0.0.0 Safari/537.36"
    ),
}

def patch_nba_api_headers() -> None:
    try:
        from nba_api.stats.library import http as stats_http
        from nba_api.library import http as base_http

        stats_http.STATS_HEADERS = NBA_STATS_HEADERS
        stats_http.NBAStatsHTTP.headers = NBA_STATS_HEADERS

        # Reset sessions so stale connections drop
        stats_http.NBAStatsHTTP._session = None
        base_http.NBAHTTP._session = None

    except Exception as e:
        print("Header patch failed:", e)

patch_nba_api_headers()
'''

# retry wrapper with exponential delay
def retry(func, retries=100):
    def retry_wrapper(*args, **kwargs):
        attempts = 0

        while attempts < retries:
            try:
                return func(*args, **kwargs)
            except (requests.exceptions.RequestException, json.JSONDecodeError) as e:
                attempts += 1
                delay = min(1500, 10 * (2 ** attempts) + random.uniform(0, 5))

                print(e)
                print(f"--> Retrying in {delay:.1f}s... (attempt {attempts}/{retries})")
                time.sleep(delay)

        return None

    return retry_wrapper

# return the total number of "All-NBA team points" a player has received in their career up to a certain year
def get_player_all_nba(pid: str, year: int) -> int:
    time.sleep(3.5 + random.random())
    awards = retry(lambda: PlayerAwards(player_id=pid, timeout=120))()
    df = awards.get_data_frames()[0]

    df['START_YEAR'] = df['SEASON'].str[:4].astype(int)

    all_nba_df = df[
        (df['DESCRIPTION'].str.contains('All-NBA', case=False)) & (df['START_YEAR'] <= year)
    ][['ALL_NBA_TEAM_NUMBER']]

    points_map = {1: 7, 2: 5, 3: 3} # pretty arbitrary numbers but total should encapsulate All-NBA presence as opposed to fringe all-star

    points = sum(points_map.get(int(num), 0) for num in all_nba_df['ALL_NBA_TEAM_NUMBER'])

    return points

# hard coded champions for each season
def season_champ(year: int) -> str:
    champs = {
        1980: "Boston Celtics",
        1981: "Los Angeles Lakers",
        1982: "Philadelphia 76ers",
        1983: "Boston Celtics",
        1984: "Los Angeles Lakers",
        1985: "Boston Celtics",
        1986: "Los Angeles Lakers",
        1987: "Los Angeles Lakers",
        1988: "Detroit Pistons",
        1989: "Detroit Pistons",
        1990: "Chicago Bulls",
        1991: "Chicago Bulls",
        1992: "Chicago Bulls",
        1993: "Houston Rockets",
        1994: "Houston Rockets",
        1995: "Chicago Bulls",
        1996: "Chicago Bulls",
        1997: "Chicago Bulls",
        1998: "San Antonio Spurs",
        1999: "Los Angeles Lakers",
        2000: "Los Angeles Lakers",
        2001: "Los Angeles Lakers",
        2002: "San Antonio Spurs",
        2003: "Detroit Pistons",
        2004: "San Antonio Spurs",
        2005: "Miami Heat",
        2006: "San Antonio Spurs",
        2007: "Boston Celtics",
        2008: "Los Angeles Lakers",
        2009: "Los Angeles Lakers",
        2010: "Dallas Mavericks",
        2011: "Miami Heat",
        2012: "Miami Heat",
        2013: "San Antonio Spurs",
        2014: "Golden State Warriors",
        2015: "Cleveland Cavaliers",
        2016: "Golden State Warriors",
        2017: "Golden State Warriors",
        2018: "Toronto Raptors",
        2019: "Los Angeles Lakers",
        2020: "Milwaukee Bucks",
        2021: "Golden State Warriors",
        2022: "Denver Nuggets",
        2023: "Boston Celtics",
        2024: "Oklahoma City Thunder"
    }

    return champs[year]


# return dataframe containing metrics for every team in a season
def build_season_dataset(year: int) -> pd.DataFrame:
    time.sleep(3.5 + random.random())
    stats = retry(lambda: LeagueDashTeamStats(
        season=year,
        season_type_all_star='Regular Season',
        measure_type_detailed_defense='Advanced',
        timeout=120
    ))()

    dataframe = stats.get_data_frames()[0][
        ['TEAM_ID', 'TEAM_NAME', 'NET_RATING', 'NET_RATING_RANK', 'AST_TO', 'AST_TO_RANK', 'PIE', 'PIE_RANK', 'EFG_PCT', 'EFG_PCT_RANK']
    ]
    dataframe['ALL_NBA'] = 0
    dataframe['SEASON'] = year
    dataframe['CHAMP'] = 0

    teams_in_season = len(dataframe)
    n = 0

    # iterate through teams
    for index, row in dataframe.iterrows():
        time.sleep(3.5 + random.random())
        team_id = row['TEAM_ID']
        all_nba_total = 0

        # get roster
        roster = retry(lambda: CommonTeamRoster(team_id=team_id, season=year, timeout=120))()

        n+=1
        print(f"({n}/{teams_in_season})")

        roster_df = roster.get_data_frames()[0]

        # iterate through players
        for pid in roster_df['PLAYER_ID']:
            all_nba_total += get_player_all_nba(pid, year)

        # save total
        dataframe.at[index, 'ALL_NBA'] = all_nba_total


    dataframe.loc[dataframe['TEAM_NAME'] == season_champ(year), 'CHAMP'] = 1

    return dataframe

for year in range(1996, 2025): # data only available from 1996-97 season onwards
    print(f"\nbuilding {year} season...")
    season_df = build_season_dataset(year)

    if season_df is not None and not season_df.empty:
        season_df.to_csv(f"../data/nba_predict_model_dataset_{year}.csv", index=False)
        print(f"saved {year} season to csv.")

    if year < 2024:
        pause = random.uniform(60, 90)
        print(f"pausing {pause:.1f}s before next season...")
        time.sleep(pause)
