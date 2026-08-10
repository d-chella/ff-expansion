You are a python programmer specializing in fantasy football analysis. Create a python library to analyze the rosters in a dynasty fantasy football league to determine how to expand the number of teams in the league.

The library should handle the following:
1. Get league rosters, starting positions, bench/taxi sizes from the Sleeper API
2. Determine league settings like Superflex, TE premium
3. Get player and draft pick values from fantasycalc.com according to the target expansion size and league settings. Always assume full PPR
4. Calculate total team value, total team value excluding picks and taxi players, starting lineup values and bench values. Normalize the values to a constant total number of players per team based on the number starting lineup and bench slots in the league. Use this normalized roster for further calculations
5. Calculate a baseline starting lineup value based on the lowest starter value among current teams minus a discount factor
6. Calculate a baseline bench value based on the lowest bench value among current teams minus a discount factor
7. Calculate different expansion scenarios such as:
- Each team protects a starting lineup (or X amount of players) and  expansion teams pick from the remaining players
- Each team nominates a set of players for the expansion teams to pick from
- Each team nominates a set of players that fulfills a minimum value corresponding to the baseline value
- Each team nominates 2 sets of players that each fulfill a minimum value correpsonding to the baseline values for starters and bench
- The discount factor is made up through an extra donation of picks / taxi players
8. Simulate an expansion draft and calculate the new total, starter and bench values of each team
9. Calculate the number of players and total value lost from each original team
10. Allow for different expansion roster targets (i.e. pick enough players to fill:  a starting lineup, a full roster, something in between)
11. Post-draft, the expansion teams get the first choice of free agents to round out their rosters. Then current teams add free agents to replace their lost players according to the order in which their players were picked in the draft.
12. Plot metrics like team/starter/bench values and the value lost per team
13. Simulate nominated players from each team by finding a set of players that fulfills donation values

Ask for more information if necessary



Next steps:
- exclude taxi and picks the plotting and team value calculations
- only consider the top 19 players (9 starter + 10 bench) for each of the current teams in the plotting and team value calculations
- Loss plot: only plot the loss, not the pre and post expansion values
- clearly show the gap in starter value and bench value between expansion and current teams after the draft (i.e. expansion teams need X amount of value to make up the difference to the lowest post-exapansion starting lineup)
- mandate that current teams additionally give up one or more draft picks or taxi-eligible players to compensate expansion teams for the starting lineup gap
- add option for anonymized plots. Each plot only distinguishes between current teams and expansion teams. Results in each plot are sorted from highest (starter/bench/loss) value.

- figure out a way to include the free agent draft, after the expansion draft

