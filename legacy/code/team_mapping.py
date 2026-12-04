#user defined function to give the input for FinalLR.py and FinalSVM.py to give user input of stadium and team so that team can select bat or bowl
def get_user_input():
    # Stadium and team mapping
    stadiums = [
        'Rajiv Gandhi International Stadium, Uppal',
        'Maharashtra Cricket Association Stadium',
        'Saurashtra Cricket Association Stadium',
        'Holkar Cricket Stadium',
        'M Chinnaswamy Stadium',
        'Wankhede Stadium',
        'Eden Gardens',
        'Feroz Shah Kotla',
        'Punjab Cricket Association IS Bindra Stadium, Mohali',
        'Green Park',
        'Punjab Cricket Association Stadium, Mohali',
        'Sawai Mansingh Stadium',
        'MA Chidambaram Stadium, Chepauk',
        'Dr DY Patil Sports Academy',
        'Newlands',
        "St George's Park",
        'Kingsmead',
        'SuperSport Park',
        'Buffalo Park',
        'New Wanderers Stadium',
        'De Beers Diamond Oval',
        'OUTsurance Oval',
        'Brabourne Stadium',
        'Sardar Patel Stadium, Motera',
        'Barabati Stadium',
        'Vidarbha Cricket Association Stadium, Jamtha',
        'Himachal Pradesh Cricket Association Stadium',
        'Nehru Stadium',
        'Dr. Y.S. Rajasekhara Reddy ACA-VDCA Cricket Stadium',
        'Subrata Roy Sahara Stadium',
        'Shaheed Veer Narayan Singh International Stadium',
        'JSCA International Stadium Complex',
        'Sheikh Zayed Stadium',
        'Sharjah Cricket Stadium',
        'Dubai International Cricket Stadium'
    ]
    teams = [
        'Sunrisers Hyderabad',
        'Mumbai Indians',
        'Gujarat Lions',
        'Rising Pune Supergiant',
        'Royal Challengers Bangalore',
        'Kolkata Knight Riders',
        'Delhi Daredevils',
        'Kings XI Punjab',
        'Chennai Super Kings',
        'Rajasthan Royals',
        'Deccan Chargers',
        'Kochi Tuskers Kerala',
        'Pune Warriors',
        'Rising Pune Supergiants'
    ]

    # Map stadiums and teams to numbers
    stadium_mapping = {i + 1: name for i, name in enumerate(stadiums)}
    team_mapping = {i + 1: name for i, name in enumerate(teams)}

    # User input for stadium
    print("\nSelect a stadium:")
    for number, name in stadium_mapping.items():
        print(f"{number}: {name}")
    stadium_choice = int(input("Enter the number for the stadium: "))
    ground = stadium_mapping.get(stadium_choice, None)

    # User input for team
    print("\nSelect a team:")
    for number, name in team_mapping.items():
        print(f"{number}: {name}")
    team_choice = int(input("Enter the number for the team: "))
    team = team_mapping.get(team_choice, None)

    return ground, team
