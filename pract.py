import pandas as pd
import scipy.stats as sc
import numpy as np
lyambda = 0.05

GREEN = "\033[38;5;78m"
PURPLE = "\033[38;5;55m"
END = "\033[0m"

ds = pd.read_csv(r'C:\Users\Master\Downloads\dirty_customers.csv', engine='python')
ds = ds.drop(columns='unused_flag')
ds = ds.drop_duplicates(subset=['customer_id'], keep = 'first')
ds['notes'] = ds['notes'].str.replace('\x00', ' ') #- нулевой символ

to_filter = ['full_name', 'account_status', 'country', 'email', 'signup_date', 'notes']
empty = ['n/a', '-', 'none', 'null', '?', '']

#фильтр мусора и обрезка пробелов
for i in to_filter:
    ds[i] = ds[i].str.strip().str.replace(r'\s+', ' ', regex=True).str.lower()
    ds[i] = ds[i].replace(empty, pd.NA)

#замена числовых ошибок на среднее
age = pd.to_numeric(ds['age'].astype(str).str.strip(), errors='coerce')
age = age.where((age >= 0) & (age <= 150))
ds['age'] = age.fillna(age.mean())

amount = pd.to_numeric(ds['order_amount'].astype(str).str.strip(), errors='coerce')
amount = amount.where((amount >= 0) & (amount != 1000000))
ds['order_amount'] = amount.fillna(amount.mean())

#даты
d = ds['signup_date'].str.strip()
iso = pd.to_datetime(d, format='%Y-%m-%d', errors='coerce')
dash = pd.to_datetime(d, format='%d-%m-%Y', errors='coerce')
slash = pd.to_datetime(d, format='%m/%d/%Y', errors='coerce')
text = pd.to_datetime(d, format='%B %d, %Y', errors='coerce')
ds['signup_date'] = iso.fillna(dash).fillna(slash).fillna(text)

#разбираемся со странами
ds['country'] = ds['country'].replace('united kingdom', 'uk')
ds['country'] = ds['country'].replace('u.s.a.', 'usa')
ds['country'] = ds['country'].replace('united states', 'usa')

#фиксим записи
garbage = ['lorem ipsum dolor sit amet', 'test', 'sample', '�� corrupted note �']
for d in garbage:
    ds['notes'] = ds['notes'].replace(d, pd.NA)
ds['notes'] = ds['notes'].replace('reciã©ved partial refund', 'received partial refund')


#дописываем фамилии тк есть фулл версии
to_add = [ ['hank moor', 'carol whit'], ['alice johnso', 'david brow', 'jack anderso', 'grace wilso'], 
           ['frank mille', 'ivy taylo'] ]
to_add_letter = ['e', 'n', 'r']

#без списковые
ds['full_name'] = ds['full_name'].replace('bob smit', 'bob smith')
ds['full_name'] = ds['full_name'].replace('eve davi', 'eve davis')

#по списку
for t in range(len(to_add)):
    for i in range(len(to_add[t])):
        ds['full_name'] = ds['full_name'].replace(to_add[t][i], to_add[t][i] + to_add_letter[t] )


#считаем всевозможные статистики

#объемы
print()
print(f'{GREEN}Форма данных: {ds.shape}{END}')
print('\n' + f'{PURPLE}уникальных элементов в выборках: {END}')
print(ds.nunique().to_frame('unique').T)

#числовые столбцы
print('\n'+'\n')
print(f'{GREEN}числовые столбцы - все 3 группы статистик: меры центральных тенденций, меры разброса, меры формы{END}')

#меры центральных тенденций
print('\n' + f'{PURPLE}центральные: {END}')
age_avg = np.mean(ds['age'])
amount_avg = np.mean(ds['order_amount'])
age_mo = sc.mode(ds['age'])
amount_mo = sc.mode(ds['order_amount'])
age_me = np.median(ds['age'])
amount_me = np.median(ds['order_amount'])

table = pd.DataFrame(
    {
        'mean': [age_avg, amount_avg],
        'median': [age_me, amount_me],
        'mode': [age_mo.mode, amount_mo.mode], #mo = (mode, count)
    },
    index=['age', 'order_amount'],
)
print(table.round(2))

#меры отклонений
print('\n' + f'{PURPLE}отклонения: {END}')
age_var = round(np.var(ds['age'], ddof=1), 3) #n-1 степеней свободы
age_std = round(age_var**0.5, 2)
age_min = np.min(ds['age'])
age_max = np.max(ds['age'])
age_r = age_max - age_min
age_q1 = np.quantile(ds['age'], 0.25)
age_q3 = np.quantile(ds['age'], 0.75)
age_iqr = age_q3 - age_q1

amount_var = round(np.var(ds['order_amount'], ddof=1), 3) #n-1 степеней свободы
amount_std = round(amount_var**0.5, 2)
amount_min = np.min(ds['order_amount'])
amount_max = np.max(ds['order_amount'])
amount_r = amount_max - amount_min
amount_q1 = np.quantile(ds['order_amount'], 0.25)
amount_q3 = np.quantile(ds['order_amount'], 0.75)
amount_iqr = amount_q3 - amount_q1

table = pd.DataFrame(
    {
        'var': [age_var, amount_var],
        'std': [age_std, amount_std],
        'min': [age_min, amount_min],
        'max': [age_max, amount_max],
        'range': [age_r, amount_r],
        'q1': [age_q1, amount_q1],
        'q3': [age_q3, amount_q3],
        'iqr': [age_iqr, amount_iqr],
    },
    index=['age', 'order_amount'],
)
print(table)

#меры формы
print()
print('\n' + f'{PURPLE}форма: {END}')
age_asim = sc.skew(ds['age'], bias=False) #false = n-1
age_exsc = sc.kurtosis(ds['age'], fisher=True, bias=False) #true = -3

amount_asim = sc.skew(ds['order_amount'], bias=False)
amount_exsc = sc.kurtosis(ds['order_amount'], fisher=True, bias=False)

table = pd.DataFrame(
    {
    'asim': [age_asim, amount_asim],
    'exscess': [age_exsc, amount_exsc] 
    },
    index = ['age', 'order_amount'],
)
print(table)
print()


#нечисловые данные
#1ая группа - account_status, country, region
print('\n' + f'{GREEN}нечисловая группа с 2 значениями: считаем только моду, частоты и таблицу сопряженности{END}' + '\n')

def freq_table(col):
    abs_fr = ds[col].value_counts()
    norm_fr = ds[col].value_counts(normalize=True)
    return pd.DataFrame({'absolute_freq' : abs_fr, 'normalised_freq': norm_fr})
status = freq_table("account_status")
country = freq_table("country")
region =  freq_table("region")
print(status.round(3))
print()
print(country.round(3))
print()
print(region.round(3))
print()

print(f'{PURPLE}мода:{END}')
print(f'account_status: {status["absolute_freq"].idxmax()}, country: {country["absolute_freq"].idxmax()}, region: {region["absolute_freq"].idxmax()}')


print('\n' + f'{PURPLE}таблицы сопряженности{END}' + '\n')
print(pd.crosstab(ds['account_status'], ds['country']))
print()
print(pd.crosstab(ds['account_status'], ds['region']))
print()
print(pd.crosstab(ds['country'], ds['region']))
print()


#2 группа - full_name, notes
print('\n' + f'{GREEN}нечисловая группа с множественными значениями: считаем только моду и частоты{END}' + '\n')

def freq_table(col):
    abs_fr = ds[col].value_counts()
    norm_fr = ds[col].value_counts(normalize=True)
    return pd.DataFrame({'absolute_freq' : abs_fr, 'normalised_freq': norm_fr})
names = freq_table("full_name")
notes = freq_table("notes")
print(names.round(3))
print()
print(notes.round(3))
print()
print(f'{PURPLE}мода:{END}')
print(f'full_name: {names["absolute_freq"].idxmax()}, notes: {notes["absolute_freq"].idxmax()}')
print()


#3 группа - signup_date
print('\n' + f'{GREEN}нечисловая группа дат регистрации: посмотрим мин, макс и моду{END}' + '\n')
date_fr = ds["signup_date"].value_counts()
date_min = np.min(ds["signup_date"])
date_max = np.max(ds["signup_date"])
date_mo = date_fr.idxmax()

table = pd.DataFrame(
    {
        "min": [date_min],
        "max": [date_max],
    },
    index=["signup_date"],
)
print(table)
print()
print(f'{PURPLE}мода:{END} signup_date: {date_mo}, частота: {date_fr.max()}')
print()



#лучше бы в дедлок поиграл 


