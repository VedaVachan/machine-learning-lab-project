import numpy as np
import pandas as pd
import time
from scipy.special import softmax
from numpy.random import default_rng

rng = default_rng(seed=42)     
np.random.seed(0)

#data load
def load_csv(path):
    df=pd.read_csv(path)
    return df.values


#metrics
def accuracy(pred,y):
    return np.mean(pred==y)

def confusion_matrix(pred,y,C=10):
    cm=np.zeros((C,C),dtype=int)
    for t,p in zip(y,pred):
        cm[int(t),int(p)] +=1
    return cm

def precision_macro(pred,y):
    cm = confusion_matrix(pred,y)
    vals=[]
    for c in range(10):
        tp=cm[c,c]
        fp=cm[:,c].sum()-tp
        vals.append(tp/(tp+fp+1e-9))
    return np.mean(vals)

def recall_macro(pred,y):
    cm=confusion_matrix(pred,y)
    vals=[]
    for c in range(10):
        tp = cm[c,c]
        fn = cm[c,:].sum()-tp
        vals.append(tp/(tp+fn+1e-9))
    return np.mean(vals)

def macro_f1(pred,y):
    p=precision_macro(pred,y)
    r=recall_macro(pred,y)
    return 2*p*r/(p+r+1e-9)

# Random Forest 
class DecisionTree:
    #pixels (0 to 1) are grouped into bins, so all thresholds of a feature are checked together
    BINS=16

    def __init__(self,max_depth=15,max_features=28,min_samples=2):
        self.max_depth=max_depth
        self.max_features=max_features
        self.min_samples=min_samples

    def fit(self,B,y):
        #B holds the bin number of every pixel
        self.feature=[]
        self.split_bin=[]
        self.left=[]
        self.right=[]
        self.label=[]
        self._build(B,y,np.arange(len(y)),0)
        self.feature=np.array(self.feature)
        self.split_bin=np.array(self.split_bin)
        self.left=np.array(self.left)
        self.right=np.array(self.right)
        self.label=np.array(self.label)

    def _build(self,B,y,idx,depth):
        node=len(self.label)
        counts=np.bincount(y[idx],minlength=10)
        self.label.append(counts.argmax())
        self.feature.append(-1)      #-1 means leaf
        self.split_bin.append(0)
        self.left.append(-1)
        self.right.append(-1)

        if depth>=self.max_depth or len(idx)<self.min_samples or counts.max()==len(idx):
            return node

        split=self._best_split(B,y,idx,counts)
        if split is None:
            return node

        f,b=split
        go_left=B[idx,f]<=b
        self.feature[node]=f
        self.split_bin[node]=b
        self.left[node]=self._build(B,y,idx[go_left],depth+1)
        self.right[node]=self._build(B,y,idx[~go_left],depth+1)
        return node

    def _best_split(self,B,y,idx,counts):
        m=min(self.max_features,B.shape[1])
        features=np.random.choice(B.shape[1],m,replace=False)

        #count samples for every (feature, bin, digit)
        sub=B[idx][:,features].astype(int)
        codes=(np.arange(m)*self.BINS+sub)*10+y[idx][:,None]
        hist=np.bincount(codes.ravel(),minlength=m*self.BINS*10).reshape(m,self.BINS,10)

        left=hist.cumsum(axis=1)[:,:-1,:]
        right=counts-left
        nl=left.sum(axis=2)
        nr=right.sum(axis=2)
        valid=(nl>0)&(nr>0)
        if not valid.any():
            return None

        #lowest weighted gini = highest value of this score
        score=(left**2).sum(axis=2)/np.maximum(nl,1)+(right**2).sum(axis=2)/np.maximum(nr,1)
        score=np.where(valid,score,-1)
        i,b=np.unravel_index(score.argmax(),score.shape)
        return features[i],b

    def predict(self,B):
        node=np.zeros(len(B),dtype=int)
        while True:
            active=np.where(self.feature[node]>=0)[0]
            if len(active)==0:
                return self.label[node]
            cur=node[active]
            go_left=B[active,self.feature[cur]]<=self.split_bin[cur]
            node[active]=np.where(go_left,self.left[cur],self.right[cur])

class SimpleRandomForest:
    def __init__(self,n_trees=60,max_depth=15,max_features=28):
        self.n_trees=n_trees
        self.max_depth=max_depth
        self.max_features=max_features

    def _to_bins(self,X):
        bins=DecisionTree.BINS
        return np.minimum((X*bins).astype(np.uint8),bins-1)

    def fit(self,X,y):
        start=time.time()
        n=X.shape[0]
        B=self._to_bins(X)
        self.trees=[]
        for _ in range(self.n_trees):
            idx=np.random.choice(n,n,replace=True)
            tree=DecisionTree(self.max_depth,self.max_features)
            tree.fit(B[idx],y[idx])
            self.trees.append(tree)
        self.train_time=time.time() - start

    def predict(self,X):
        B=self._to_bins(X)
        all_preds=np.array([tree.predict(B) for tree in self.trees])  # (n_trees, n_samples)
        final=[]
        for i in range(all_preds.shape[1]):
            final.append(np.bincount(all_preds[:, i], minlength=10).argmax())
        return np.array(final)


#XGBoost-like(multiclass gradient boosting)
class RegStump:
    def fit(self,X,y_residual,features,n_thresh=20):
        n=X.shape[0]
        best_err=1e18

        for f in features:
            col=X[:,f]

            thresholds=np.random.choice(col,size=min(n_thresh,len(col)),replace=False)

            for thr in thresholds:
                left=col <= thr
                right= ~left

                if not left.any() or not right.any():
                    continue

                lpred=y_residual[left].mean()
                rpred=y_residual[right].mean()

                preds=np.where(left,lpred,rpred)
                err=np.sum((y_residual - preds)**2)

                if err < best_err:
                    best_err=err
                    self.feature=f
                    self.threshold=thr
                    self.left_pred=lpred
                    self.right_pred=rpred

    def predict(self,X):
        left=X[:,self.feature] <= self.threshold
        return np.where(left,self.left_pred,self.right_pred)

class XGBoostLike:
    def __init__(self,n_iters=30,lr=0.3,max_features=100):
        self.n_iters=n_iters
        self.lr=lr
        self.max_features=max_features
        self.trees=[]  

    def fit(self,X,y):
        start=time.time()
        n,d=X.shape
        K=10
        F=np.zeros((n,K))
        #one hot labels
        Y=np.zeros((n,K))
        Y[np.arange(n),y]=1

        for it in range(self.n_iters):
            probs=softmax(F,axis=1)  # (n, K)
            residuals=Y-probs    

            stumps_k=[]
            for k in range(K):
                features=np.random.choice(d,min(self.max_features,d),replace=False)
                stump=RegStump()
                stump.fit(X,residuals[:,k],features,n_thresh=8)
                # predict residuals
                pred_r=stump.predict(X)
                F[:,k] +=self.lr*pred_r
                stumps_k.append(stump)
            self.trees.append(stumps_k)

        self.train_time=time.time() - start

    def predict(self,X):
        n=X.shape[0]
        K=10
        F=np.zeros((n,K))
        for stumps_k in self.trees:
            for k, stump in enumerate(stumps_k):
                F[:,k] += self.lr*stump.predict(X)
        probs=softmax(F,axis=1)
        return np.argmax(probs,axis=1)

# Logistic regression(Softmax Regression)
class SoftmaxRegression:
    def __init__(self,lr=0.05,epochs=60):
        self.lr=lr
        self.epochs=epochs

    def fit(self,X,y):
        start=time.time()
        m,n=X.shape
        K=10
        Y=np.zeros((m,K))
        Y[np.arange(m),y]=1
        self.W=np.zeros((n,K))
        for _ in range(self.epochs):
            logits=X @ self.W
            probs=softmax(logits,axis=1)
            grad=(X.T @ (probs-Y))/m
            self.W -= self.lr*grad
        self.train_time=time.time() - start

    def predict(self,X):
        logits=X @ self.W
        probs=softmax(logits,axis=1)
        return np.argmax(probs,axis=1)

# KNN

class KNN:
    def __init__(self,k=3):
        self.k=k

    def fit(self,X,y):
        start=time.time()
        self.X_train=X
        self.y_train=y
        self.train_time=time.time() - start

    def predict(self,X):
        preds=[]
        for x in X:
            dist=np.linalg.norm(self.X_train - x,axis=1)
            k_idx=np.argsort(dist)[:self.k]
            k_labels=self.y_train[k_idx]
            preds.append(np.bincount(k_labels,minlength=10).argmax())
        return np.array(preds)


#now run all models in order and print results

def run_all():
    train=load_csv("MNIST_train.csv")
    test=load_csv("MNIST_validation.csv")

    # columns: label (the digit), 784 pixels, even (not used)
    X_train=train[:,1:-1]/255.0
    y_train=train[:,0].astype(int)
    X_test=test[:,1:-1]/255.0
    y_test=test[:,0].astype(int)

    results = []

    # 1) Random Forest
    rf=SimpleRandomForest(n_trees=60,max_depth=15,max_features=28)
    rf.fit(X_train,y_train)
    rp=rf.predict(X_test)
    acc=accuracy(rp,y_test)
    prec=precision_macro(rp,y_test)
    rec=recall_macro(rp,y_test)
    f1=macro_f1(rp,y_test)
    print("\n RANDOM FOREST Results")
    print(f"Accuracy:   {acc:.4f}")
    print(f"Precision:  {prec:.4f}")
    print(f"Recall:     {rec:.4f}")
    print(f"F1 Score:   {f1:.4f}")
    print(f"Train Time: {rf.train_time:.2f} sec")
    results.append(("RandomForest", acc, prec, rec, f1, rf.train_time))

    # 2) XGBoost-like
    xgb=XGBoostLike(n_iters=50,lr=0.20,max_features=200)
    xgb.fit(X_train,y_train)
    xp=xgb.predict(X_test)
    acc=accuracy(xp,y_test)
    prec=precision_macro(xp,y_test)
    rec=recall_macro(xp,y_test)
    f1=macro_f1(xp,y_test)
    print("\n XGBOOST-LIKE results")
    print(f"Accuracy:   {acc:.4f}")
    print(f"Precision:  {prec:.4f}")
    print(f"Recall:     {rec:.4f}")
    print(f"F1 Score:   {f1:.4f}")
    print(f"Train Time: {xgb.train_time:.2f} sec")
    results.append(("XGBoostLike", acc, prec, rec, f1, xgb.train_time))

    # 3) Softmax Regression
    soft=SoftmaxRegression(lr=0.1,epochs=120)
    soft.fit(X_train, y_train)
    sp=soft.predict(X_test)
    acc=accuracy(sp,y_test)
    prec=precision_macro(sp,y_test)
    rec=recall_macro(sp,y_test)
    f1=macro_f1(sp,y_test)
    print("\n SOFTMAX REGRESSION results ")
    print(f"Accuracy:   {acc:.4f}")
    print(f"Precision:  {prec:.4f}")
    print(f"Recall:     {rec:.4f}")
    print(f"F1 Score:   {f1:.4f}")
    print(f"Train Time: {soft.train_time:.2f} sec")
    results.append(("SoftmaxReg", acc, prec, rec, f1, soft.train_time))

    # 4) KNN
    knn=KNN(k=7)
    knn.fit(X_train,y_train)
    kp=knn.predict(X_test)
    acc=accuracy(kp,y_test)
    prec=precision_macro(kp,y_test)
    rec=recall_macro(kp,y_test)
    f1=macro_f1(kp,y_test)
    print("\n KNN results ")
    print(f"Accuracy:   {acc:.4f}")
    print(f"Precision:  {prec:.4f}")
    print(f"Recall:     {rec:.4f}")
    print(f"F1 Score:   {f1:.4f}")
    print(f"Train Time: {knn.train_time:.4f} sec")
    results.append(("KNN", acc, prec, rec, f1, knn.train_time))

    # Final comparison table
    print("\n\n COMPARISON TABLE ")
    print("{:<15} {:>10} {:>12} {:>12} {:>10} {:>12}".format(
        "Model", "Accuracy", "Precision", "Recall", "F1", "TrainingTime"
    ))
    for name, acc, prec, rec, f1, t in results:
        print("{:<15} {:10.2f} {:12.4f} {:12.4f} {:10.4f} {:12.3f}".format(
            name, acc, prec, rec, f1, t
        ))


if __name__=="__main__":
    run_all()
