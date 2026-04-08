def load_data(path):
    import pandas as pd

    df = pd.read_csv(path, sep=" ", header=None)

    df.columns = [
        "CheckingAccountStatus","Duration","CreditHistory","Purpose","CreditAmount",
        "SavingsAccount","EmploymentDuration","InstallmentRate","PersonalStatusSex",
        "OtherDebtors","ResidenceDuration","Property","Age",
        "OtherInstallmentPlans","Housing","ExistingCredits","Job",
        "NumberOfPeople","Telephone","ForeignWorker","Target"
    ]

    df["Target"] = df["Target"].map({1: 0, 2: 1})

    return df