# Учебный проект: временные ряды и волатильность (синтетические данные). Python 3.11+
# pip install numpy pandas matplotlib seaborn statsmodels arch pmdarima scikit-learn
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
import pmdarima as pm
from arch import arch_model
from statsmodels.stats.diagnostic import het_arch, acorr_ljungbox
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.seasonal import seasonal_decompose
from sklearn.metrics import mean_squared_error, mean_absolute_percentage_error
sns.set_theme(style='whitegrid')

# Задание 1
rng = np.random.RandomState(6)
T, omega, alpha, beta, gamma = 1000, .06, .12, .80, .06
eps = rng.standard_normal(T)
r, sigma2 = np.zeros(T), np.zeros(T)
sigma2[0] = omega / max(1e-6, 1-alpha-beta-gamma/2)
for t in range(1,T):
    sigma2[t] = omega + alpha*r[t-1]**2 + gamma*(r[t-1]<0)*r[t-1]**2 + beta*sigma2[t-1]
    r[t] = np.sqrt(sigma2[t])*eps[t]
returns = pd.Series(r, index=pd.date_range('2010-01-01', periods=T, freq='B'), name='Доходность валютной пары №2')
print(returns.head(), returns.describe(), sep='\n')
fig, ax = plt.subplots(2,1,figsize=(14,8))
returns.plot(ax=ax[0], title=returns.name)
(returns**2).plot(ax=ax[1], title='Квадраты доходности', color='darkorange')
plt.tight_layout(); plt.show()
stat, p, f, fp = het_arch(returns, nlags=10)
print(f'ARCH-LM: {stat:.4f}, p={p:.10g}; F={f:.4f}, p={fp:.10g}')
models = {
    'GARCH': arch_model(returns, vol='Garch', p=1,q=1,dist='normal').fit(disp='off'),
    'EGARCH': arch_model(returns, vol='EGarch', p=1,o=1,q=1,dist='normal').fit(disp='off'),
    'GJR-GARCH': arch_model(returns, vol='Garch',p=1,o=1,q=1,dist='normal').fit(disp='off')}
for name, model in models.items():
    print(name, model.summary(), sep='\n')
print(pd.DataFrame({name: {'AIC': m.aic, 'BIC': m.bic, 'Log-Likelihood': m.loglikelihood} for name,m in models.items()}).T)
best_name = min(models, key=lambda n: models[n].aic)
print('Лучшая модель:', best_name)
models[best_name].conditional_volatility.plot(figsize=(14,5),color='darkred',title='Условная волатильность — '+best_name)
plt.tight_layout(); plt.show()

# Задание 2
rng = np.random.RandomState(6)
T, s, h = 120,12,12
t = np.arange(T)
y = 100 + .15*t + 8*np.sin(2*np.pi*t/s) + .3*8*np.sin(4*np.pi*t/s) + rng.normal(0,2.5,T)
x = pd.Series(rng.normal(0,1,T)).rolling(3,min_periods=1).mean().values
df = pd.DataFrame({'Продажи': y+3*x,'Расходы_на_рекламу':x},index=pd.date_range('2010-01-01',periods=T,freq='MS'))
print(df.head(),df.describe(),sep='\n')
fig, ax = plt.subplots(2,1,figsize=(14,8))
df['Продажи'].plot(ax=ax[0],label='Продажи')
df['Продажи'].rolling(12).mean().plot(ax=ax[0],label='Скользящее среднее',color='red'); ax[0].legend()
df['Расходы_на_рекламу'].plot(ax=ax[1],color='darkorange'); plt.tight_layout(); plt.show()
seasonal_decompose(df['Продажи'],model='additive',period=12).plot(); plt.tight_layout(); plt.show()
for name, series in [('Исходный',df['Продажи']),('Первое',df['Продажи'].diff()),('Сезонное',df['Продажи'].diff(12)),('Оба',df['Продажи'].diff(12).diff())]:
    a = adfuller(series.dropna()); print(f'{name}: ADF={a[0]:.4f}, p={a[1]:.6g}')
train,test = df['Продажи'].iloc[:-h],df['Продажи'].iloc[-h:]
train_x,test_x = df[['Расходы_на_рекламу']].iloc[:-h],df[['Расходы_на_рекламу']].iloc[-h:]
print('Train:',len(train),'Test:',len(test))
plt.figure(figsize=(14,5)); plt.plot(train,label='Train'); plt.plot(test,label='Test'); plt.axvline(test.index[0],color='red',linestyle='--'); plt.legend(); plt.show()
auto_model = pm.auto_arima(train,seasonal=True,m=s,trace=True,stepwise=True,suppress_warnings=True,error_action='ignore')
print(auto_model.summary()); print(auto_model.order,auto_model.seasonal_order)
kw = dict(order=auto_model.order,seasonal_order=auto_model.seasonal_order,trend='c' if auto_model.with_intercept else 'n')
sarima = sm.tsa.statespace.SARIMAX(train,**kw).fit(disp=False)
sarimax = sm.tsa.statespace.SARIMAX(train,exog=train_x,**kw).fit(disp=False)
print(sarima.summary()); print(sarimax.summary())
forecasts = {'SARIMA':sarima.get_forecast(steps=h).predicted_mean,'SARIMAX':sarimax.get_forecast(steps=h,exog=test_x).predicted_mean}
metrics = pd.DataFrame({name:{'RMSE':np.sqrt(mean_squared_error(test, pred)), 'MAPE (%)':100*mean_absolute_percentage_error(test,pred)} for name,pred in forecasts.items()}).T
print(metrics.round(4))
plt.figure(figsize=(14,6)); plt.plot(train.iloc[-36:],label='Обучение',color='gray'); plt.plot(test,label='Факт',color='black',marker='o')
for name,pred in forecasts.items(): plt.plot(pred,label=f'{name} (MAPE={metrics.loc[name,"MAPE (%)"]:.2f}%)',marker='s',linestyle='--')
plt.axvline(test.index[0],color='red',linestyle=':'); plt.legend(); plt.tight_layout(); plt.show()
print('Коэффициент рекламы:',sarimax.params['Расходы_на_рекламу'],'p:',sarimax.pvalues['Расходы_на_рекламу'],'Сходимость:',sarimax.mle_retvals.get('converged'))
for name,model in [('SARIMA',sarima),('SARIMAX',sarimax)]:
    print(name,acorr_ljungbox(model.resid.dropna(),lags=[10],return_df=True),sep='\n')
sarimax.plot_diagnostics(figsize=(14,10)); plt.tight_layout(); plt.show()
