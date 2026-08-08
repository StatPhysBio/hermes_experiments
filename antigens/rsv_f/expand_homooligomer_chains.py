
import pandas as pd

df = pd.read_csv('mutations_all.csv')
df['chain'] = df['chain'].apply(lambda x: f'{x}-B-C')
df.to_csv('mutations_all.csv', index=False)


df = pd.read_csv('mutations_postfusion_all.csv')
df['chain'] = df['chain'].apply(lambda x: f'{x}-C-E' if x == 'A' else f'{x}-D-F')
df.to_csv('mutations_postfusion_all.csv', index=False)

