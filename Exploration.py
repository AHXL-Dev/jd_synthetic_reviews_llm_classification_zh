

'''  探索数据   '''

import pandas as pd
pd.set_option('display.max_colwidth', None)  
pd.set_option('display.max_columns', None)  
# 处理好 txt 文件，转成dataframe
df = pd.read_csv(
    'dev.txt',
    sep='\t',
    header=None,
    names=['label', 'review_text', 'review_date', 'purchase_date', 'user_id', 'helpful_votes']
)

df['review_date'] = pd.to_datetime(df['review_date'])
df['purchase_date'] = pd.to_datetime(df['purchase_date'])
df['sentiment'] = df['label'].map({1: 'positive', 0: 'negative'})

print(df.head())



# 数据有更多负面评论，但是这不应该会影响分析的项目
df['sentiment'].value_counts()

# 这个数据时间范围是什么？

## (2014-12-19)
df['purchase_date'].min()

## (2019-05-25)
df['purchase_date'].max()



#  我要看一下有用数的评论特点是什么

df['helpful_votes'].max()  
df['review_text'][df['helpful_votes'] == 1]

# 有些评论会说出来产品，有些不会。我觉得，可以先让LLM来产品然后存在新的行里 


