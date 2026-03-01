
''' 注册
- 如果你要运行这个代码，你需要提供自己的LLM API Key。我用的是OpenRouter的API
- 我建议你用一个善于处理中文的模型。我用的是deepseek/deepseek-v3.2
- 数据是京东模拟评论数据：
-- 胡勇军. Jd.com Chinese fake review dataset[DS/OL]. V1. Science Data Bank, 2023[2026-02-23]. 
   https://cstr.cn/31253.11.sciencedb.j00133.00268. CSTR:31253.11.sciencedb.j00133.00268.
'''

from pydantic import BaseModel
from typing import Optional
import os
from openai import OpenAI
from datetime import datetime
from dotenv import load_dotenv
import logging
import pandas as pd
import re
from datetime import datetime


logging.basicConfig(level=logging.INFO)


# 按照你自己要用的LLMAPI，来改一下。Temperature是一个控制生成文本随机程度。数字越大，生成的文本月随机。
load_dotenv(dotenv_path="在这儿加", override=True)
TEMPERATURE = 0.2
api_key = os.getenv("在这儿加")
client = OpenAI(
        base_url="在这儿加，例如OPENROUTER",
        api_key=api_key
    )




# 我发现有些日期有问题，review_date 和 purchase_date 有时候会在一起，我需要把它们分开来
def fix_dates(row):
    review_date = str(row['review_date']).strip()
    dates = re.findall(r'\d{4}/\d+/\d+\s+\d+:\d+', review_date)
    if len(dates) == 2:
        row['review_date'] = dates[0].strip()
        row['purchase_date'] = dates[1].strip()
    
    return row


def load_examples():
    df = pd.read_csv('train_sample.csv')
    df = df[['label', 'review_text', 'review_date', 'purchase_date', 'user_id', 'helpful_votes']]
    return df[['review_text', 'product_name', 'product_brand', 'product_type']].to_dict(orient='records')


class Product(BaseModel):
    product_name: Optional[str] = None # 具体型号
    product_brand: Optional[str] = None # 品牌
    product_type: Optional[str] = None # 类别



def getProduct (row,max_tokens=200):
    
    feedback_text = row['review_text']
    print(feedback_text)
    

                  
    goal = "提取产品信息"
    instructions = '''
                  信息是： 数据是京东平台的评论。

                  你要提取的信息是：
                    - 产品名称（product_name）
                    - 产品品牌（product_brand）
                    - 产品类别（product_type）

                  有些评论会直接提到这些信息，有一些评论你要仔细思考才能提出来信息来。还有一些评论没有提到这些信息的，或者只会有其中一部分信息的。
                  '''
    rules = """
            - 尽量试试着提出信息，但是不要编造信息。如果真的不知道，就返回 null
            - 如果评论中没有提到具体型号，product_name 返回 null
            - 如果评论中没有提到品牌，product_brand 返回 null
            - 如果评论中没有提到类别，product_type 返回 null
            - 只返回 JSON 格式，不要多余的解释
            - 所有回答必须用中文
           """
    

    prompt_summarise = f"""
    
    你是一个数据分析专家。
    你的特殊技巧是你可以阅读文字然后提取重要信息，按照客户的要求。

    你的目标是：{goal}。
    你要按照以下规则来提取信息：
    {instructions}
  
    你必须遵守以下规则：
    {rules}
    
    请分析以下评论：
    "{feedback_text}"
    
    请只返回以下 JSON 格式：
    {{
        "product_name": "产品名称或null",
        "product_brand": "品牌或null",
        "product_type": "产品类别或null"
    }}

    例子：
    评论："买了苹果iPhone X，很好用"
    输出：{{"product_name": "iPhone X", "product_brand": "苹果", "product_type": "手机"}}
    
    评论："很好用，颜色颜值好看。拍照清晰所见即所拍，各种吊炸天的黑科技在体验里面没说出来。苹果的拍视频能力在手机里面算是第一不接受反驳。人像效果，无线充电，nfc刷地铁强大。流畅得飞起。自己有两个手机这是第三个所以不需要大内存。很流畅，ios也该开放的开发，很丝滑很柔顺。很喜欢很棒的手机，苹果手机。"
    输出：{{"product_name": null, "product_brand": "苹果", "product_type": "手机"}}
    
    评论："华为mate20pro真的太好了，麒麟980芯片，拍照完爆其他手机"
    输出：{{"product_name": "Mate 20 Pro", "product_brand": "华为", "product_type": "手机"}}
    
    评论："金士顿U盘速度很快，插上电脑秒传文件"
    输出：{{"product_name": null, "product_brand": "金士顿", "product_type": "U盘"}}

    评论："耳机音质很好，戴着很舒服"
    输出：{{"product_name": null, "product_brand": null, "product_type": "耳机"}}
    
    评论："物流很快，很满意"
    输出：{{"product_name": null, "product_brand": null, "product_type": null}}


    """
    
    response = client.beta.chat.completions.parse(
            model="建议使用一个善于处理中文的模型，例如deepseek-v3.2",
            messages=[{"role": "user", "content": prompt_summarise}],
            temperature=TEMPERATURE,
            max_tokens=max_tokens,
            response_format=Product
        )
    response = response.choices[0].message.parsed
    print(response)
 
    return pd.Series({
        'product_name': response.product_name,
        'product_brand': response.product_brand,
        'product_type': response.product_type
    })


'''
df = pd.read_csv(
    'train.txt',
    sep='\t',
    header=None,
    names=['label', 'review_text', 'review_date', 'purchase_date', 'user_id', 'helpful_votes']
)
df = df.apply(fix_dates, axis=1)
'''

def accuracy(y_true, y_pred):
    def normalize(v):
        if v is None or str(v).lower() in ['null', 'nan', 'none', '']:
            return None
        return str(v).strip()
    y_true = normalize(y_true)
    y_pred = normalize(y_pred)
    if y_true == y_pred:
        return 1
    else:        
        return 0
    



df = pd.read_csv('train_sample.csv')

#df['purchase_date'] = pd.to_datetime(df['purchase_date'].str.strip(),format='mixed')
#df['sentiment'] = df['label'].map({1: 'positive', 0: 'negative'})
#df = df.sample(20)
df[['pred_product_name', 'pred_product_brand', 'pred_product_type']] = df.apply(getProduct, axis=1)
df['match_product_name'] = df.apply(lambda row: accuracy(row['product_name'], row['pred_product_name']), axis=1)
df['match_product_brand'] = df.apply(lambda row: accuracy(row['product_brand'], row['pred_product_brand']), axis=1)
df['match_product_type'] = df.apply(lambda row: accuracy(row['product_type'], row['pred_product_type']), axis=1)

print(f"具体型号准确率: {df['match_product_name'].mean():.2f}")
print(f"品牌准确率: {df['match_product_brand'].mean():.2f}")
print(f"类别准确率: {df['match_product_type'].mean():.2f}")

df.to_csv(f'train_with_llm_output_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv', index=False)




