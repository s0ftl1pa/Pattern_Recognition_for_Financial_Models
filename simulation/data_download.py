
import pandas as pd
import yfinance as yf
import os
proxy = 'http://127.0.0.1:7078' # 代理设置，此处修改
os.environ['HTTP_PROXY'] = proxy
os.environ['HTTPS_PROXY'] = proxy
def downloader(dir_path='/data/', ticker_symbol='^GSPC', start_date='1928-01-03', end_date='1988-10-19', interval='1d'):
    data = yf.download(ticker_symbol, start=start_date, end=end_date, interval=interval)
    path = os.getcwd()+dir_path+ticker_symbol+'_'+start_date+'-'+end_date+'.csv'
    data.to_csv(path)
    print('Data downloaded at '+path)
    return data, path

data, path = downloader()
print(data.head())
print(data.shape)


