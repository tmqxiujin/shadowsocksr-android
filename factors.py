import pandas as pd
import numpy as np

class HighFrequencyFactors:
    def __init__(self, df):
        """
        初始化因子计算类
        df: 包含高频数据的DataFrame，需要包含以下列:
            'timestamp': 时间戳
            'bid1_price', 'ask1_price': 买一价, 卖一价
            'bid1_vol', 'ask1_vol': 买一量, 卖一量
            'last_price': 最新成交价
            'volume': 成交量 (累计或当前tick)
            'amount': 成交额 (累计或当前tick)
            (可选 'bid2_price', 'ask2_price' 等用于深度因子)
        """
        self.df = df.copy()
        self._preprocess()

    def _preprocess(self):
        """预处理数据"""
        # 计算中间价
        self.df['mid_price'] = (self.df['bid1_price'] + self.df['ask1_price']) / 2
        # 计算收益率 (log returns)
        self.df['log_ret'] = np.log(self.df['mid_price'] / self.df['mid_price'].shift(1)).fillna(0)
    
    def factor_1_order_imbalance(self):
        """
        因子1: 订单簿不平衡 (Order Imbalance)
        逻辑: (买一量 - 卖一量) / (买一量 + 卖一量)
        含义: 衡量买卖盘压力差异，正值暗示买压，负值暗示卖压。
        """
        return (self.df['bid1_vol'] - self.df['ask1_vol']) / (self.df['bid1_vol'] + self.df['ask1_vol'])

    def factor_2_weighted_mid_price_deviation(self):
        """
        因子2: 加权中间价偏离度 (Weighted Mid Price Deviation)
        逻辑: 加权中间价 = (买一价 * 卖一量 + 卖一价 * 买一量) / (买一量 + 卖一量)
             因子 = 加权中间价 - 普通中间价
        含义: 考虑了挂单量的价格重心偏离。
        """
        wmp = (self.df['bid1_price'] * self.df['ask1_vol'] + self.df['ask1_price'] * self.df['bid1_vol']) / \
              (self.df['bid1_vol'] + self.df['ask1_vol'])
        return wmp - self.df['mid_price']

    def factor_3_realized_volatility(self, window=20):
        """
        因子3: 实现波动率 (Realized Volatility)
        逻辑: 过去N个Tick的收益率标准差
        含义: 衡量近期市场活跃度和风险。
        """
        return self.df['log_ret'].rolling(window=window).std()

    def factor_4_past_return(self, window=10):
        """
        因子4: 过去一段时间的收益 (Momentum/Reversal)
        逻辑: 过去N个Tick的累计收益
        含义: 捕捉极短期的动量或反转效应。
        """
        return self.df['mid_price'].pct_change(window)

    def factor_5_spread(self):
        """
        因子5: 买卖价差 (Bid-Ask Spread)
        逻辑: 卖一价 - 买一价
        含义: 衡量流动性成本和市场紧张程度。
        """
        return self.df['ask1_price'] - self.df['bid1_price']

    def factor_6_volume_acceleration(self, window=10):
        """
        因子6: 成交量加速度 (Volume Acceleration)
        逻辑: 当前成交量 / 过去N个Tick的成交量均值
        含义: 突发成交量的变化，往往预示价格变动。
        注意: 这里假设df['volume']是当前tick的成交量，如果是累计值需先做差分
        """
        # 假设输入是累计成交量，先计算delta
        if 'volume_delta' not in self.df.columns:
             self.df['volume_delta'] = self.df['volume'].diff().fillna(0)
        
        avg_vol = self.df['volume_delta'].rolling(window=window).mean()
        # 避免除以0
        return self.df['volume_delta'] / (avg_vol + 1e-8)

    def factor_7_trade_imbalance(self, window=20):
        """
        因子7: 成交不平衡 (Trade Imbalance)
        逻辑: 过去N个Tick中，(主动买入量 - 主动卖出量) / 总成交量
        注意: 需要判断主动买卖方向，这里简化使用价格变动方向近似
        """
        # 价格上涨视为主动买入，下跌视为主动卖出
        direction = np.sign(self.df['log_ret'])
        
        if 'volume_delta' not in self.df.columns:
             self.df['volume_delta'] = self.df['volume'].diff().fillna(0)
             
        signed_vol = self.df['volume_delta'] * direction
        return signed_vol.rolling(window=window).sum() / (self.df['volume_delta'].rolling(window=window).sum() + 1e-8)

    def factor_8_price_position(self, window=20):
        """
        因子8: 价格相对位置 (Price Position)
        逻辑: (当前价格 - 过去N个Tick最低价) / (过去N个Tick最高价 - 过去N个Tick最低价)
        含义: 类似KDJ中的RSV，衡量当前价格在近期区间的位置。
        """
        low = self.df['mid_price'].rolling(window=window).min()
        high = self.df['mid_price'].rolling(window=window).max()
        return (self.df['mid_price'] - low) / (high - low + 1e-8)

    def factor_9_depth_imbalance_ratio(self):
        """
        因子9: 深度不平衡比率 (Depth Imbalance Ratio) - 假设有L2数据
        逻辑: 如果有5档数据，计算 (Sum(Bid_Vols) - Sum(Ask_Vols)) / (Sum(Bid_Vols) + Sum(Ask_Vols))
        注意: 这里仅演示，如果只有1档则退化为因子1。这里模拟如果有bid2/ask2的情况。
        """
        bid_cols = [c for c in self.df.columns if 'bid' in c and 'vol' in c]
        ask_cols = [c for c in self.df.columns if 'ask' in c and 'vol' in c]
        
        total_bid_vol = self.df[bid_cols].sum(axis=1)
        total_ask_vol = self.df[ask_cols].sum(axis=1)
        
        return (total_bid_vol - total_ask_vol) / (total_bid_vol + total_ask_vol)

    def factor_10_kurtosis(self, window=50):
        """
        因子10: 收益率峰度 (Kurtosis)
        逻辑: 过去N个Tick收益率的峰度
        含义: 衡量极端行情的可能性，高频下高峰度可能预示跳跃风险或机会。
        """
        return self.df['log_ret'].rolling(window=window).kurt()

def generate_mock_data(n=1000):
    """生成模拟的高频Tick数据"""
    np.random.seed(42)
    base_price = 100
    prices = base_price + np.cumsum(np.random.randn(n) * 0.05)
    
    data = {
        'timestamp': pd.date_range(start='2023-01-01', periods=n, freq='500ms'),
        'last_price': prices,
        'bid1_price': prices - np.abs(np.random.randn(n) * 0.01),
        'ask1_price': prices + np.abs(np.random.randn(n) * 0.01),
        'bid1_vol': np.abs(np.random.randn(n) * 100 + 100),
        'ask1_vol': np.abs(np.random.randn(n) * 100 + 100),
        'volume': np.cumsum(np.abs(np.random.randn(n) * 10)), # 累计成交量
    }
    
    # 模拟2档数据
    data['bid2_price'] = data['bid1_price'] - 0.01
    data['ask2_price'] = data['ask1_price'] + 0.01
    data['bid2_vol'] = np.abs(np.random.randn(n) * 50 + 50)
    data['ask2_vol'] = np.abs(np.random.randn(n) * 50 + 50)
    
    return pd.DataFrame(data)

if __name__ == "__main__":
    # 1. 生成数据
    df = generate_mock_data()
    print("数据生成完毕，前5行:")
    print(df[['timestamp', 'last_price', 'bid1_price', 'ask1_price']].head())
    
    # 2. 计算因子
    hf = HighFrequencyFactors(df)
    
    results = pd.DataFrame()
    results['F1_OrderImbalance'] = hf.factor_1_order_imbalance()
    results['F2_WMP_Dev'] = hf.factor_2_weighted_mid_price_deviation()
    results['F3_RVOL'] = hf.factor_3_realized_volatility()
    results['F4_PastRet'] = hf.factor_4_past_return()
    results['F5_Spread'] = hf.factor_5_spread()
    results['F6_VolAccel'] = hf.factor_6_volume_acceleration()
    results['F7_TradeImbalance'] = hf.factor_7_trade_imbalance()
    results['F8_PricePos'] = hf.factor_8_price_position()
    results['F9_DepthImbal'] = hf.factor_9_depth_imbalance_ratio()
    results['F10_Kurtosis'] = hf.factor_10_kurtosis()
    
    print("\n因子计算完毕，因子相关性矩阵:")
    print(results.corr())
    
    # 保存结果示例
    results.head(50).to_csv('factors_sample.csv')
    print("\n前50行因子值已保存至 factors_sample.csv")
