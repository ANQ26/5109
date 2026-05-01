from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime, timedelta
import random
import json

from src.models import Event, EventCategory, Sentiment


class MockEventGenerator:
    PRESET_EVENTS = [
        {
            "title": "政府发布新环境保护政策，计划5年内实现碳中和",
            "description": "今日，环境保护部发布了一项雄心勃勃的计划，旨在推动全国范围内的碳中和转型。政策包括对清洁能源产业的补贴、高排放企业的碳税、以及对绿色出行的激励措施。专家预计这将对经济结构产生深远影响。",
            "category": "policy",
            "source": "国家环保部",
            "source_trust_score": 0.85,
            "sentiment_bias": 0,
            "reach_estimate": 500000,
            "media_coverage": 0.9,
            "keywords": ["碳中和", "环境保护", "清洁能源", "碳税", "政策"],
        },
        {
            "title": "知名科技公司发布年度财报，净利润同比下降20%",
            "description": "国内领先的科技巨头今日发布了其2024年度财务报告。数据显示，尽管收入保持稳定增长，但受研发投入增加和市场竞争加剧影响，净利润较去年同期下降了20%。公司CEO表示将继续加大在人工智能领域的投资。",
            "category": "economy",
            "source": "财经日报",
            "source_trust_score": 0.75,
            "sentiment_bias": -1,
            "reach_estimate": 300000,
            "media_coverage": 0.7,
            "keywords": ["科技公司", "财报", "净利润", "人工智能", "投资"],
        },
        {
            "title": "社交媒体平台因数据泄露事件面临监管调查",
            "description": "据多家媒体报道，一家拥有数亿用户的社交媒体平台近期发生了重大用户数据泄露事件。监管部门已宣布将对该事件展开全面调查，重点关注平台的数据安全措施和用户隐私保护机制。该事件已引发公众对个人数据安全的广泛担忧。",
            "category": "technology",
            "source": "网络安全新闻",
            "source_trust_score": 0.8,
            "sentiment_bias": -2,
            "reach_estimate": 800000,
            "media_coverage": 0.85,
            "keywords": ["数据泄露", "隐私保护", "社交媒体", "监管调查", "数据安全"],
        },
        {
            "title": "教育部宣布高考改革新方案，将增加综合评价权重",
            "description": "教育部今日公布了新一轮高考改革方案。根据新方案，未来高考将更加注重学生的综合素质评价，除传统的笔试成绩外，社会实践、创新能力、品德表现等也将纳入评价体系。教育专家对此改革意见不一，有人认为更加全面，也有人担心公平性问题。",
            "category": "social",
            "source": "教育部",
            "source_trust_score": 0.9,
            "sentiment_bias": 0,
            "reach_estimate": 600000,
            "media_coverage": 0.8,
            "keywords": ["高考改革", "教育", "综合素质评价", "公平性", "教育部"],
        },
        {
            "title": "某城市发生群体性事件，警方已介入处理",
            "description": "今日下午，某城市中心区域发生了一起规模较大的群体性聚集事件。目击者称，聚集人群情绪激动，现场有少量财物损失。当地警方已迅速出动维持秩序，并与事件组织者进行对话。目前事件正在有序处理中，官方呼吁公众保持理性，通过合法渠道表达诉求。",
            "category": "social",
            "source": "当地公安部门",
            "source_trust_score": 0.7,
            "sentiment_bias": -1,
            "reach_estimate": 1200000,
            "media_coverage": 0.95,
            "keywords": ["群体性事件", "警方", "秩序", "诉求", "公众"],
        },
        {
            "title": "新型疫苗获批上市，预防效果高达95%",
            "description": "国家药品监督管理局今日宣布，一种针对常见传染病的新型疫苗已正式获批上市。临床试验数据显示，该疫苗的预防有效率达到95%，且安全性良好。卫生部门表示将尽快启动大规模接种计划，优先保障高风险人群。",
            "category": "social",
            "source": "国家药监局",
            "source_trust_score": 0.9,
            "sentiment_bias": 1,
            "reach_estimate": 700000,
            "media_coverage": 0.85,
            "keywords": ["疫苗", "防疫", "临床试验", "接种", "卫生部门"],
        },
        {
            "title": "央行宣布降息0.25个百分点，刺激经济增长",
            "description": "中央银行今日宣布，将基准利率下调0.25个百分点。这是今年以来的首次降息。分析人士认为，此举旨在应对当前经济下行压力，刺激消费和投资。金融市场对此反应积极，股市开盘后应声上涨。",
            "category": "economy",
            "source": "中央银行",
            "source_trust_score": 0.95,
            "sentiment_bias": 1,
            "reach_estimate": 400000,
            "media_coverage": 0.75,
            "keywords": ["降息", "货币政策", "经济增长", "股市", "央行"],
        },
        {
            "title": "网红直播带货涉嫌虚假宣传，监管部门立案调查",
            "description": "近期，一名拥有数千万粉丝的网红主播因直播带货中涉嫌虚假宣传被消费者举报。据举报人提供的视频证据显示，该主播在直播中对某款产品的功效进行了夸大描述，与实际情况严重不符。市场监管部门已对此立案调查，表示将依法严肃处理。",
            "category": "social",
            "source": "市场监管报",
            "source_trust_score": 0.8,
            "sentiment_bias": -2,
            "reach_estimate": 900000,
            "media_coverage": 0.9,
            "keywords": ["直播带货", "虚假宣传", "网红", "消费者", "监管调查"],
        },
    ]
    
    ADDITIONAL_TOPICS = [
        ("新能源汽车补贴政策调整", "policy"),
        ("某明星偷税漏税事件曝光", "social"),
        ("AI技术突破引发就业担忧", "technology"),
        ("房价调控新政出台", "policy"),
        ("食品安全问题曝光", "social"),
        ("互联网巨头反垄断调查", "economy"),
        ("教育培训机构整治", "social"),
        ("医疗改革新进展", "policy"),
        ("股市大幅波动", "economy"),
        ("区块链技术应用推广", "technology"),
    ]
    
    @classmethod
    def generate_event(
        cls,
        category: Optional[EventCategory] = None,
        sentiment_bias: Optional[Sentiment] = None,
    ) -> Event:
        if category and random.random() < 0.7:
            preset = cls._find_preset_by_category(category)
        elif len(cls.PRESET_EVENTS) > 0 and random.random() < 0.6:
            preset = random.choice(cls.PRESET_EVENTS)
        else:
            preset = cls._generate_custom_event()
        
        category_enum = EventCategory(preset["category"])
        
        if sentiment_bias is None:
            bias_value = preset["sentiment_bias"]
            bias = Sentiment(bias_value)
        else:
            bias = sentiment_bias
        
        return Event(
            title=preset["title"],
            description=preset["description"],
            category=category_enum,
            sentiment_bias=bias,
            source=preset["source"],
            source_trust_score=preset["source_trust_score"],
            occurrence_time=datetime.now() - timedelta(hours=random.randint(1, 72)),
            publish_time=datetime.now() - timedelta(hours=random.randint(0, 24)),
            reach_estimate=preset["reach_estimate"],
            media_coverage=preset["media_coverage"],
            related_keywords=preset.get("keywords", []),
        )
    
    @classmethod
    def generate_events(cls, count: int = 1) -> List[Event]:
        return [cls.generate_event() for _ in range(count)]
    
    @classmethod
    def _find_preset_by_category(cls, category: EventCategory) -> Dict:
        category_str = category.value
        matching = [e for e in cls.PRESET_EVENTS if e["category"] == category_str]
        
        if matching:
            return random.choice(matching)
        
        return random.choice(cls.PRESET_EVENTS)
    
    @classmethod
    def _generate_custom_event(cls) -> Dict:
        if not cls.ADDITIONAL_TOPICS:
            return random.choice(cls.PRESET_EVENTS)
        
        title, category = random.choice(cls.ADDITIONAL_TOPICS)
        
        sentiment_values = [-2, -1, 0, 1, 2]
        sentiment_weights = [0.15, 0.25, 0.2, 0.25, 0.15]
        bias = random.choices(sentiment_values, weights=sentiment_weights, k=1)[0]
        
        sources = ["央视新闻", "环球时报", "澎湃新闻", "界面新闻", "财新网", "虎嗅网", "36氪"]
        source = random.choice(sources)
        
        descriptions = {
            "policy": f"政府近期发布了关于{title}的最新政策文件。该政策引起了社会各界的广泛关注和讨论。",
            "economy": f"关于{title}的最新经济数据今日公布。分析师认为这将对市场产生深远影响。",
            "social": f"{title}事件持续发酵，引发公众热议。各方观点不一，争论仍在继续。",
            "technology": f"最新研究显示{title}取得了突破性进展。专家预计这将改变行业格局。",
            "news": f"最新消息：{title}。更多详情请关注后续报道。",
        }
        
        description = descriptions.get(category, f"关于{title}的最新进展。")
        
        return {
            "title": title,
            "description": description,
            "category": category,
            "source": source,
            "source_trust_score": random.uniform(0.6, 0.9),
            "sentiment_bias": bias,
            "reach_estimate": random.randint(100000, 1000000),
            "media_coverage": random.uniform(0.5, 0.9),
            "keywords": [title.split()[0] if " " in title else title],
        }


class NewsAPIClient:
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key
        self.enabled = api_key is not None
    
    def fetch_latest_news(
        self,
        country: str = "cn",
        category: Optional[str] = None,
        page_size: int = 10,
    ) -> List[Event]:
        if not self.enabled or not self.api_key:
            return MockEventGenerator.generate_events(min(5, page_size))
        
        try:
            import httpx
            
            url = "https://newsapi.org/v2/top-headlines"
            params = {
                "country": country,
                "apiKey": self.api_key,
                "pageSize": page_size,
            }
            
            if category:
                params["category"] = category
            
            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params=params)
                data = response.json()
                
                if data.get("status") != "ok":
                    return MockEventGenerator.generate_events(min(5, page_size))
                
                events = []
                for article in data.get("articles", []):
                    event = self._article_to_event(article)
                    if event:
                        events.append(event)
                
                if not events:
                    return MockEventGenerator.generate_events(min(5, page_size))
                
                return events
                
        except Exception as e:
            print(f"News API error: {e}, using mock data")
            return MockEventGenerator.generate_events(min(5, page_size))
    
    def fetch_everything(
        self,
        query: str,
        page_size: int = 10,
    ) -> List[Event]:
        if not self.enabled or not self.api_key:
            return MockEventGenerator.generate_events(min(5, page_size))
        
        try:
            import httpx
            
            url = "https://newsapi.org/v2/everything"
            params = {
                "q": query,
                "apiKey": self.api_key,
                "pageSize": page_size,
                "sortBy": "publishedAt",
            }
            
            with httpx.Client(timeout=10.0) as client:
                response = client.get(url, params=params)
                data = response.json()
                
                if data.get("status") != "ok":
                    return MockEventGenerator.generate_events(min(5, page_size))
                
                events = []
                for article in data.get("articles", []):
                    event = self._article_to_event(article)
                    if event:
                        events.append(event)
                
                if not events:
                    return MockEventGenerator.generate_events(min(5, page_size))
                
                return events
                
        except Exception as e:
            print(f"News API error: {e}, using mock data")
            return MockEventGenerator.generate_events(min(5, page_size))
    
    def _article_to_event(self, article: Dict) -> Optional[Event]:
        title = article.get("title", "")
        if not title or title == "[Removed]":
            return None
        
        description = article.get("description") or ""
        source = article.get("source", {}).get("name", "Unknown")
        
        published_at = article.get("publishedAt")
        if published_at:
            try:
                from dateutil import parser
                publish_time = parser.isoparse(published_at)
            except Exception:
                publish_time = datetime.now()
        else:
            publish_time = datetime.now()
        
        category_map = {
            "business": "economy",
            "entertainment": "social",
            "general": "news",
            "health": "social",
            "science": "technology",
            "sports": "social",
            "technology": "technology",
        }
        
        category_str = article.get("category", "news")
        category = EventCategory(category_map.get(category_str, "news"))
        
        return Event(
            title=title,
            description=description,
            category=category,
            sentiment_bias=Sentiment.NEUTRAL,
            source=source,
            source_trust_score=0.7,
            occurrence_time=publish_time,
            publish_time=publish_time,
            reach_estimate=100000,
            media_coverage=0.6,
            related_keywords=[],
        )


class EventManager:
    def __init__(self, api_key: Optional[str] = None):
        self.news_client = NewsAPIClient(api_key)
        self.mock_generator = MockEventGenerator()
    
    def get_events(
        self,
        count: int = 5,
        use_api: bool = False,
        category: Optional[EventCategory] = None,
    ) -> List[Event]:
        if use_api and self.news_client.enabled:
            events = self.news_client.fetch_latest_news(page_size=count)
        else:
            events = []
            for _ in range(count):
                event = self.mock_generator.generate_event(category=category)
                events.append(event)
        
        return events
    
    def search_events(
        self,
        query: str,
        count: int = 10,
        use_api: bool = False,
    ) -> List[Event]:
        if use_api and self.news_client.enabled:
            return self.news_client.fetch_everything(query, page_size=count)
        else:
            return self.mock_generator.generate_events(count)


mock_event_generator = MockEventGenerator()
