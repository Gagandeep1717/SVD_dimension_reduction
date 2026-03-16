import numpy as np 
import pandas as pd 
import matplotlib.pyplot as plt
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.decomposition import TruncatedSVD
from kneed import KneeLocator
from sqlalchemy import create_engine
from urllib.parse import quote 

# create a database connection 
user = 'root'
pw = 'tiger'
db = 'svd_db'
engine = create_engine(f"mysql+pymysql://{user}:{pw}@localhost/{db}")

# import the data from laptop to py 
university = pd.read_excel(r"C:\Users\cmgag\OneDrive\Desktop\gd SVD\University_SVD.xlsx")

# dump the data from py to db 
university.to_sql("univ_svd",con = engine,if_exists = 'replace',index = False)

sql = 'select * from univ_svd'

df = pd.read_sql_query(sql, con = engine)

# perform exploratory data analysis

# datapreprocessing 

df1 = df.drop(['UnivID'],axis = 1)
df1.isnull().sum()
df1.info()
df1.describe()

# select only numeric features form df1 to perform svd

num_feature = df1.select_dtypes(exclude = ['object']).columns

#  define the truncated svd for the 6 features 
svd = TruncatedSVD(n_components=6)

#define the pipline 
#simple imputer for imputing the missing values 
#starndardize the valuyes before applying svd
#implement the svd 

num_pipline = make_pipeline(SimpleImputer(strategy='mean'),StandardScaler(),svd)

# pass the raw data through the pipline and fit the model 

processed  = num_pipline.fit(df1[num_feature])


# save the model into the local system 
import joblib
joblib.dump(processed,'svd_DR')

import os
os.getcwd()

# import the saved the model by using joblib
model = joblib.load("svd_DR")

# apply the transformation by using the model and see the svd values 
svd_res = pd.DataFrame(model.transform(df1[num_feature]))

# lets see the weights 
svd.components_

#lets see the varience ratio of the each column 
print(svd.explained_variance_ratio_)

#lets see the cumulative sum of varience 
var1 = np.cumsum(svd.explained_variance_ratio_)

#lets plot the cumsum varience 
plt.plot(var1, color = 'red')

# Adding comments to the plot
plt.xlabel('Number of Components')  # Labeling the x-axis
plt.ylabel('Cumulative Explained Variance (%)')  # Labeling the y-axis
plt.title('Variance Plot for SVD Components')  # Adding title to the plot

plt.show()

# KneeLocator
# Importing the KneeLocator class from the kneed module
from kneed import KneeLocator

# Creating a KneeLocator object to identify the knee/elbow point in the cumulative explained variance plot
# range(len(var1)) represents the x-values (number of components)
# var1 represents the y-values (cumulative explained variance percentage)
# curve='concave' specifies the type of curve to fit (concave or convex)
# direction='increasing' indicates the direction of the curve
kl = KneeLocator(range(len(var1)), var1, curve = 'concave', direction = "increasing") 

# Accessing the identified knee/elbow point from the KneeLocator object
kl.elbow

# Setting the style of the plot to seaborn for better aesthetics
plt.style.use("ggplot")

# Plotting the cumulative explained variance percentage as a function of the number of components
plt.plot(range(len(var1)), var1)

# Setting x-ticks to be at integer positions (number of components)
plt.xticks(range(len(var1)))

# Labeling the y-axis as "variance"
plt.ylabel("Cumulative Explained Variance (%)")

# Adding a vertical line at the knee/elbow point identified by KneeLocator
plt.axvline(x=kl.elbow, color='r', label='axvline - full height', ls='--')

# Displaying the plot
plt.show()

# lets create a final dataset from the svd ie : by feture extraction 
final_res = pd.concat([df.Univ,svd_res.iloc[:,:3]],axis = 1)
final_res.columns = ['Univ','svd0','svd1','svd2']


# lets test our model on new dataset 

# load the data 
newdf = pd.read_excel(r"C:\Users\cmgag\OneDrive\Desktop\gd SVD\new_Univ_4_pred.xlsx")

# remove the unwantred data 
newdf1 = newdf.drop(['UnivID'],axis = 1)

#select only numeric features 
new_num_features = newdf1.select_dtypes(exclude = ['object']).columns

# pass this data to the model pipelinr 

new_res =pd.DataFrame(model.transform(newdf1[new_num_features])) 

# end of svd