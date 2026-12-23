import scanpy as sc
import squidpy as sq
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import math

res=pd.read_csv('../results/flow_colitis_TMs.csv',index_col=0)
p=res.name.unique().tolist()
g=res.group.unique().tolist()
df=pd.DataFrame(index=g,columns=p)
for i in df.index:
    for j in df.columns:
        df.loc[i,j]=res.loc[(res.group==i)&(res.name==j)]['contribution.scaled'].values[0]
df=df.astype(float)
df.to_csv('../results/flow_colitis_TM_matrix.csv')

obs=pd.DataFrame(index=df.columns,columns=['TM'])
for i in obs.index:
    obs.loc[i,'TM']=df[i].sort_values(ascending=False).index[0].split('_')[0]   
obs.T.to_csv('../results/flow_colitis_TM_obs.csv')
