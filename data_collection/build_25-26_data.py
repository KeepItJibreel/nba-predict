from nba_api.stats.endpoints import PlayerAwards, LeagueDashTeamStats, CommonTeamRoster
import pandas as pd
import time
import requests
import random
import json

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

    return dataframe


print(f"\nbuilding 2025-26 season...")
season_df = build_season_dataset(2025)

if season_df is not None and not season_df.empty:
    season_df.to_csv(f"../data/nba_predict_model_dataset_2025.csv", index=False)
    print(f"saved 2025-26 season to csv.")