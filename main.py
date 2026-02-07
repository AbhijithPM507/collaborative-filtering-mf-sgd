import pandas as pd
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error

movies=pd.read_csv('data/movies.dat',sep='::',engine='python',names=["movieId", "title", "genres"],encoding='latin-1')
ratings=pd.read_csv('data/ratings.dat',sep='::',engine='python',names=["userId", "movieId", "rating", "timestamp"])

df=ratings.merge(movies,on='movieId')
train_df,test_df=train_test_split(df,test_size=0.2,random_state=42)

# print("Data loaded successfully.")
# print("Number of users:", df["userId"].nunique())
# print("Number of movies:", df["movieId"].nunique())

user_ids=train_df['userId'].unique()
movie_ids=train_df['movieId'].unique()

user_to_index={u:i for i,u in enumerate(user_ids)}
movie_to_index={m:i for i,m in enumerate(movie_ids)}

num_users=len(user_ids)
num_movies=len(movie_ids)

epochs=10
lr=0.001
reg=0.02
k=20

U=np.random.normal(scale=0.1,size=(num_users,k))
M=np.random.normal(scale=0.1,size=(num_movies,k))

global_mean=train_df['rating'].mean()
bu=np.zeros(num_users)
bm=np.zeros(num_movies)



for epoch in range(epochs):
    total_err=0
    
    for row in train_df.itertuples():
        u=user_to_index[row.userId]
        m=movie_to_index[row.movieId]
        r=row.rating
        
        pred=global_mean + bu[u]+ bm[m] + np.dot(U[u],M[m])
        err= r - pred
        
        total_err += err**2
        
        bu[u]+= lr * (err - reg * bu[u])
        bm[m]+= lr * (err - reg * bm[m])
        
        U[u] += lr * (err * M[m] - reg * U[u])
        M[m] += lr * (err * U[u] - reg * M[m])
        
    rmse=np.sqrt(total_err / len(train_df))
    print(f"Epoch : {epoch+1}, Error: {rmse}")

def recommend_movies(user_id,top_k=10):
    if user_id not in user_item_matrix.index:
        print('User not found')
        return []
    
    user_index=user_item_matrix.index.get_loc(user_id)
    predictions=predicted_ratings[user_index]
    
    user_rated=user_item_matrix.iloc[user_index]
    already_rated=user_rated[user_rated>0].index
    
    prediction_series=pd.Series(
        predictions,index=user_item_matrix.columns
    )
    
    prediction_series=prediction_series.drop(already_rated)
    
    top_recommendations=prediction_series.sort_values(ascending=False).head(top_k)
    
    return top_recommendations.index

# user_id=227
# res=recommend_movies(user_id,top_k=5)
# print("Top movies:\n")
# for i in res:
#     print(i)    

actual=[]
predicted=[]

for row in test_df.itertuples():
    user_id=row.userId
    movie_id=row.movieId
    rating=row.rating
    
    if user_id in user_to_index and movie_id in movie_to_index:
        u=user_to_index[user_id]
        m=movie_to_index[movie_id]
        
        pred=global_mean + bu[u] + bm[m] +np.dot(U[u],M[m])
        pred=np.clip(pred,1,5)
        actual.append(rating)
        predicted.append(pred)
        
rmse=np.sqrt(mean_squared_error(actual,predicted))
print("RMSE: ",rmse)

def precision_at_k(k=10,threshold=0.4):
    precisions=[]
    
    for user_id in test_df['userId'].unique():
        if user_id not in user_to_index:
            continue
        
        u=user_to_index[user_id]
        
        scores=global_mean + bu[u] + bm +np.dot(U[u],M.T)
        
        train_liked=train_df[
            (train_df['userId']==user_id)
        ]['movieId']
        
        train_idx=[
            movie_to_index[m]
            for m in train_liked
            if m in movie_to_index
        ]
        
        scores[train_idx]=- np.inf
        
        top_k=np.argsort(scores)[-k:]
        
        liked_movies=test_df[
            (test_df['userId']==user_id) &
            (test_df['rating'] >= threshold)
        ]['movieId'].values
        
        if len(liked_movies)==0:
            continue
        
        liked_idx=[
            movie_to_index[m]
            for m in liked_movies
            if m in movie_to_index
        ]        
        
        hits=len(set(liked_idx).intersection(set(top_k)))
        precisions.append(hits / k)
        
    return np.mean(precisions)

print('Precision: ',precision_at_k())

def recommend(user_id,k=10):
    if user_id not in train_df['userId']:
        print('User not found!..')
        return []
    
    u=user_to_index[user_id]
    
    scores= global_mean + bu[u] + bm + np.dot(U[u],M.T)
    
    seen=train_df[train_df['userId']==user_id]['movieId'].values
    seen_idx=[movie_to_index[m] for m in seen if m in movie_to_index]
    scores[seen_idx]= - np.inf
    
    top_idx=np.argsort(scores)[-k:][::-1]
    recommend_ids=[movie_ids[i] for i in top_idx]
    
    return movies[movies['movieId'].isin(recommend_ids)]['title'].values

print(recommend(user_id=29))