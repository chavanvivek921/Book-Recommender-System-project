"""Create the Week 2 lab and execute against saved runs when available."""

from pathlib import Path
import nbformat as nb
from nbclient import NotebookClient

root = Path(__file__).resolve().parents[1]
path = root / "notebooks/Week_2_Hybrid_Recommendation.ipynb"
doc = nb.v4.new_notebook(
    metadata={
        "kernelspec": dict(name="python3", display_name="Python 3", language="python")
    }
)


def md(s):
    doc.cells.append(nb.v4.new_markdown_cell(s))


def code(s):
    doc.cells.append(nb.v4.new_code_cell(s.strip()))


md(
    """# P735 Book Recommendation · Week 2
## Can reader history and book descriptions improve recommendations?
We have two questions. Can we predict a reader's score on a 1–10 scale? Can we place a book they rated at least 8 among ten suggestions? The two tasks need different metrics and separate predictions.

Start with the Week 1 CSV exports. On first run the notebook trains both models. On subsequent runs it reads saved results. Set RETRAIN to True after changing inputs or model code."""
)
code("""from pathlib import Path
import sys, json, joblib
import pandas as pd
import numpy as np
from IPython.display import display, Markdown, Image
root = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()
sys.path.insert(0, str(root / 'src'))
import week2 as w
from recommend import recommend
from threadpoolctl import threadpool_limits
RETRAIN = False
model_path = w.LOCAL / 'hybrid.joblib'
for filename in ['Final_Merged_Dataset.csv','Book_Metadata.csv']:
    print(filename)
    display(pd.read_csv(w.DATA / filename, dtype={'ISBN':str}, nrows=3))""")
md(
    """## 1 · Split before fitting
We randomly partition unique pairs into 70% training, 20% validation and 10% final test with seed 708. Without dates, this measures held-out interactions and cannot simulate future behavior. Some users and books are absent from training. We keep these cases to measure cold start. The Week 1 summary contains holdout activity, so popularity is recalculated from the training split."""
)
code("""books, users, rows = w.load()
train, val, test = w.split(rows)
assert sum(map(len,[train,val,test])) == len(rows)
for name,data in zip(['Train','Validation','Test'],[train,val,test]):
    print(name, len(data), 'pairs,', (data[:,2]>0).sum(), 'explicit')
del books,users,rows,train,val,test""")
md(
    """## 2 · Define and train the models
**Ranking** combines log interaction counts, a 16-factor randomized SVD, cosine similarity over up to 40 readers and 60 similar items per seed, and a weighted text profile built from title, author and publisher. Each reader's component scores are scaled by their own maximum before blending. Implicit activity gets weight 0.35. Explicit scores above 4 contribute increasing positive weights. Every prior interaction is excluded from recommendations.

**Rating prediction** uses only explicit scores. We estimate regularized reader and edition offsets from the mean, then add SVD residuals and a reader-specific author adjustment. A displayed rating is independent of the order in the top ten."""
)
code(
    """display(pd.DataFrame.from_dict(w.BLENDS,orient='index',columns=['Popularity','SVD','User KNN','Item KNN','Content']))
print('Rating adjustments (latent, author)',w.RATING)
if RETRAIN or not model_path.exists() or not (w.OUT/'test_ranking.csv').exists():
    with threadpool_limits(1):
        w.evaluate()
else:
    print('Using saved evaluation and fitted model.')
def report(name):
    return pd.read_csv(w.OUT / (name+'.csv'),index_col=0)
display(report('split'))"""
)
md(
    """## 3 · Choose weights on validation
Select among the three hybrids by lowest RMSE for scores and highest NDCG@10 for lists. Keep single-method benchmarks for comparison. Each ranking sample is uniform among readers with a held-out score of at least 8. Every unseen catalog edition competes for the ten slots."""
)
code("""selection=json.loads((w.OUT/'selected.json').read_text())
for task,metric in [('ratings','RMSE'),('ranking','NDCG@10')]:
    results=report('validation_'+task)
    display(results.sort_values(metric,ascending=task=='ratings'))
    candidates=results.loc[results.index.str.startswith('Hybrid'),metric]
    assert selection['rating' if task=='ratings' else task]==(candidates.idxmin() if task=='ratings' else candidates.idxmax())
print(selection)""")
md(
    """## 4 · Final test
MAE is the average absolute error in rating points. RMSE penalizes larger mistakes more. Rounded accuracy counts exact integer matches after rounding. Within1 measures predictions within one point.

Precision is the fraction of ten suggestions that were relevant. Recall is the share of relevant books recovered. NDCG rewards hits nearer the top. Hit rate counts readers with at least one match. We average across readers. Unobserved books might still be liked."""
)
code(
    """ratings, ranking = report('test_ratings'), report('test_ranking')
display(ratings.sort_values('RMSE'),ranking.sort_values('NDCG@10',ascending=False))
assert ratings.Ratings.eq(report('split').loc['test','Explicit']).all()
assert ranking.iloc[:,:4].apply(lambda s:s.between(0,1).all()).all()
print('Lowest test RMSE:',ratings.RMSE.idxmin())
print('Highest test NDCG:',ranking['NDCG@10'].idxmax())
print('Readers with a hit:', (ranking['HitRate@10']*ranking.Sample).round().astype(int))"""
)
code("""import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
for ax,table,metric,title in zip(axes,[ratings,ranking],['RMSE','NDCG@10'],['Rating error · lower is better','Ranking quality · higher is better']):
    values=table[metric].sort_values()
    values.plot.barh(ax=ax,color=['#167970' if n.startswith('Hybrid') else '#567499' for n in values.index])
    ax.set(xlabel=metric,ylabel='',title=title)
    ax.bar_label(ax.containers[0],fmt='%.4f',padding=3,fontsize=8)
    ax.margins(x=.27)
fig.savefig(w.OUT/'test_comparison.png',dpi=220,bbox_inches='tight')
plt.close(fig)
display(Image(filename=str(w.OUT/'test_comparison.png'),width=950))""")
md(
    """## 5 · Generate recommendations
The final artifact is refitted on all interactions after evaluation. These examples demonstrate inference only. The fallback uses popular editions for a new reader. Change reader to another User-ID to explore."""
)
code("""bundle=joblib.load(model_path)
model,text,users,books,chosen=bundle
assert chosen==selection
reader=int(users[np.argmin(abs(model['seen'].getnnz(axis=1)-20))])
with threadpool_limits(1):
    suggestions=recommend(bundle,reader)
    fallback=recommend(bundle,int(users.max())+1)
seen=set(books.iloc[model['seen'][np.searchsorted(users,reader)].indices]['ISBN'])
assert seen.isdisjoint(suggestions.ISBN)
for table in [suggestions,fallback]:
    assert len(table)==table.ISBN.nunique()==10
    assert table['Estimated rating'].between(1,10).all()
    display(table)
assert fallback.Method.eq('Popularity fallback').all()
print('Verified known-reader and new-reader recommendations.')""")
md(
    """## 6 · Popularity by title and item cosine
Join on ISBN first. Then combine exact title strings across editions for the tutorial. This can combine unrelated books that share a title. The first catalog edition supplies display details.

The tutorial counts every interaction toward 250 and averages zeros too. Its score mixes engagement with preference. The second list keeps the same minimum activity but averages explicit ratings only. Use the latter to discuss reader satisfaction."""
)
code("""del bundle, model, text, users, books
import title_models as tm
import inspect
print(inspect.getsource(tm.build))
if RETRAIN or not all((w.LOCAL / (n+'.pkl')).exists() for n in tm.FILES):
    with threadpool_limits(1):
        tm.run()
title_bundle=tm.load_models()
popular,pt,catalog,similarity=title_bundle
assert popular.shape==(50,5) and popular.num_ratings.min()>=250
display(popular, pd.read_csv(w.OUT/'Top_50_Explicit.csv').head(10))""")
md(
    """## 7 · Book–reader pivot and cosine
First keep readers with more than 200 records, then keep titles with at least 50 remaining records. Multiple scores per reader and title are averaged. The tutorial fills empty cells with zero, making them indistinguishable from implicit events. The hybrid retains an independent exposure history.

Cosine is the dot product of two rating vectors divided by the product of their lengths. The diagonal is excluded by index when retrieving neighbors."""
)
code("""print('Pivot dimensions',pt.shape,'Similarity dimensions',similarity.shape)
display(pt.iloc[:6,:8])
assert similarity.shape==(len(pt),len(pt))
assert np.allclose(similarity,similarity.T,atol=1e-5)
print(inspect.getsource(tm.recommend))
def recommend(book_name):
    return tm.recommend(book_name,title_bundle)
display(pd.DataFrame(recommend('1984')))
assert recommend('missing title xyz')==[]
display(pd.read_csv(w.OUT/'Examples.csv'))""")
md(
    """## 8 · Evaluate four-title lists
Use the same training and test indices as the hybrid. Each reader needs a training title rated at least 8 in the filtered pivot and an unseen test title rated at least 8. Use the highest-rated eligible seed with ISBN as tie-breaker. Remove all seen titles before selecting four. Relevance includes titles beyond the filtered pivot. Macro F1 averages each reader's harmonic mean. Coverage divides distinct suggested titles by all distinct catalog titles. The hybrid's coverage is measured at edition level. Do not compare these different populations and cutoffs directly."""
)
code("""display(report('title_test'))
for name in tm.FILES:
    path=w.LOCAL/(name+'.pkl')
    print(path.name, path.stat().st_size,'bytes')
print('All four local exports loaded successfully.')""")
from colab_cells import prepare_week2

prepare_week2(doc)
nb.validate(doc)
nb.write(doc, path)
import sys

if "--build-only" in sys.argv:
    sys.exit(0)
NotebookClient(
    doc,
    timeout=1800,
    kernel_name="python3",
    resources={"metadata": {"path": str(path.parent)}},
).execute()
nb.validate(doc)
nb.write(doc, path.with_suffix(".executed.ipynb"))
print("Completed", len(doc.cells), "cells")
