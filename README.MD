

# 通过LLMs分类数据。

### 注册：
- 如果你要运行这个代码，你需要提供自己的LLM API Key。我用的是OpenRouter的API。
- 我建议你用一个善于处理中文的模型。我用的是deepseek/deepseek-v3.2
- 数据是京东模拟评论数据：
-- 胡勇军. Jd.com Chinese fake review dataset[DS/OL]. V1. Science Data Bank, 2023[2026-02-23]. 
   https://cstr.cn/31253.11.sciencedb.j00133.00268. CSTR:31253.11.sciencedb.j00133.00268.

- 各位，请理解，中文不是我的母语，所以你看一些说明,有可能会觉得很奇怪。因为我学中文的时候，主要是口语，所以我造句像说话一样，可能不太符合书面语的习惯


### 目的

分类京东评论按照一些特点。我选的特点是：
    - 具体型号
    - 品牌
    - 类别

### 流程

1. 首先，如果你运行按上传的代码，那这就是看训练数据的结果，接下来第六步，评估准确率。原始数据是 txt 格式，需要先把它读取并转换成 DataFrame。然后用一个函数处理日期格式问题。在 py 文件里，这个部分已经被 comment out，因为数据已经处理好了，然后我把一部分保存成csv作为训练LLM few-shot例子作用。

2. 运行函数方法LLMprompt - 给LLM描述具体提取产品信息的说明并注意些规则。比如一个规则是，如果没提到什么信息，返回Null.
   -- 注意一下， 我用的是client.beta.chat.completions.parse 。 首先，通过OpenAI程序，可以模拟GPT API运行。可是在openai()函数方法，base_url parameter可以改成API endpoint (例如 openrouter)。 最重要的是，response_format parameter，这个强迫LLM用Pydantic schema输出想要的数据。如果它不按照这个，会出来错误 （这个是我们想要的）。

   --我的Prompt明确的定义：
   ---目标
   ---说明
   ---规则

   --我强调了如果 LLM 不知道产品信息，必须返回 null。从结果来看，它很好地遵守了这个规则。
   --我提供了一些简单few-shot例子。如果要做到production-ready，必须有人工标注确认过的例子接下来用测试数据评估LLM的结果是否准确。你可以看第六步，解释一个很简单的评估的方法。

3. 用Pydantic Schema规范LLM输出 - 我每次做个LLM项目，差不多会用Pydantic. 

        class Product(BaseModel):
            product_name: Optional[str] = None # 具体型号
            product_brand: Optional[str] = None # 品牌
            product_type: Optional[str] = None # 类别
    
    - 这个Class 有三个field 。在运行LLM通过response_format parameter, 可以让LLM按照 class规范输出这些Fields
    

4. response variable 要出一个JSON结果。其实他的结构大概是这样：

    response                          # Class
    └── choices                       # 列表 (list)
        └── choices[0]                # 列表的第一个元素
            └── message               # Object
                ├── content           # Object
                └── parsed            # Product class


5. getProduct函数返回Series.index是Class属性名。 把df.apply 用在每一个行添加dataframe新列的内容。

6. 我用了一个简单的评估指标，对阵率。因为CSV已经有我认识的中国人帮我确认过，所以如果LLM达到或超过90%那就说明LLM比较准确，否则要么改prompt,要么用一个更好的LLM



