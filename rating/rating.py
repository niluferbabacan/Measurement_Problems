###################################################
# Rating Products (Ürün Puanlandırma)
###################################################

# - Average
# - Time-Based Weighted Average
# - User-Based Weighted Average
# - Weighted Rating


############################################
# Uygulama: Kullanıcı ve Zaman Ağırlıklı Kurs Puanı Hesaplama
############################################

import pandas as pd
import math
import scipy.stats as st
from sklearn.preprocessing import MinMaxScaler

pd.set_option('display.max_columns', None)
pd.set_option('display.max_rows', None)
pd.set_option('display.width', 500)
pd.set_option('display.expand_frame_repr', False)
pd.set_option('display.float_format', lambda x: '%.5f' % x)

# (50+ Saat) Python A-Z™: Veri Bilimi ve Machine Learning
# Puan: 4.8 (4.764925)
# Toplam Puan: 4611
# Puan Yüzdeleri: 75, 20, 4, 1, <1
# Yaklaşık Sayısal Karşılıkları: 3458, 922, 184, 46, 6

df = pd.read_csv("dataset/course_reviews.csv")
df.head()
df.shape

# rating dağılımı: hangi puandan kaçar tane olduğu bilgisi
df["Rating"].value_counts()

df["Questions Asked"].value_counts()

df.groupby("Questions Asked").agg({"Questions Asked": "count",
                                  "Rating": "mean"})

df.head()

# Amacımız bu kursa verilen puanların puanını hesaplamak

####################
# Average
####################

# Ortalama Puan
df["Rating"].mean()

# Bu şekildeki bir hesaplama ile son zamanlardaki trendi kaçırıyor olabiliriz.
# Memnuniyet trendini kaçırıyor olabiliriz.


# son zamanlardaki müşteri Memnuniyet trendini kaçırmamak için
# güncel trendi ortalamaya nasıl daha iyi yansıtabiliriz?
# Zamana göre ağırlıklı ortamalama hesaplaması yaparak.


####################
# Time-Based Weighted Average
####################
# Puan Zamanlarına Göre Ağırlıklı Ortalama

df.head()
df.info()
# Zamana göre işlem gerçekleştireceğimden Timestamp değişkeni object onu zaman değişkenine dönüştür.
# pandas içindeki to_datetime func. ile yaparsın

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df.info() # kontrol amaçlı datetime64 olmuş

# Yapılan tüm yorumları gün cinsinden ifade etmek için;
# bugün diye bir tarih belirleyelim ve Timestamp'leri çıkaralım

current_date = pd.to_datetime("2021-02-10 0:0:0")  #bugün diye belirlediğin tarihi string olarak gir.

df["days"] = (current_date - df["Timestamp"]).dt.days

# çıkarmanın sonucunu gün cinsinden ifade etmek için dt.days metodunu kullan

df.head()  # days adındaki kolonda kaç gün önce yorum yapıldığı yazar.


# son 30 gündeki yorumlara nasıl erişebilirim?

df[df["days"] <=30]
df[df["days"] <=30].count()

df.loc[df["days"] <=30, "Rating"].mean()

df.loc[(df["days"] > 30) & (df["days"] <=90), "Rating"].mean()

df.loc[(df["days"] > 90) & (df["days"] <=180), "Rating"].mean()

df.loc[df["days"] > 180, "Rating"].mean()

# Bu şekilde farklı zaman aralıklarında rating ortalamasını hesapladık.

# Zamanın etkisini ağırlık hesabına yansıtabiliriz
# \  kodun alt satıra geçtiğini ifade eder.
# 30 günden az olan yorumlar 28 ağırlığında gibi total ağırlık oranları 100
# Zamana göre ağırlıklı ortalamayı hesaplayalım:

df.loc[df["days"] <=30, "Rating"].mean() * 28/100 + \
    df.loc[(df["days"] > 30) & (df["days"] <= 90), "Rating"].mean() * 26/100 + \
    df.loc[(df["days"] > 90) & (df["days"] <=180), "Rating"].mean() * 24/100 + \
    df.loc[(df["days"] >180),"Rating"].mean() *22/100

# Buradaki ağırlıklı ort değerlerini (28,26,24,22) değerlerini biz değiştirebiliriz


def time_based_weighted_average(dataframe, w1=28, w2=26, w3=24, w4=22):
    return dataframe.loc[df["days"] <= 30, "Rating"].mean() * w1 / 100 + \
           dataframe.loc[(dataframe["days"] > 30) & (dataframe["days"] <= 90), "Rating"].mean() * w2 / 100 + \
           dataframe.loc[(dataframe["days"] > 90) & (dataframe["days"] <= 180), "Rating"].mean() * w3 / 100 + \
           dataframe.loc[(dataframe["days"] > 180), "Rating"].mean() * w4 / 100


time_based_weighted_average(df)
time_based_weighted_average(df,30,26,22,22)

# Artık zamana göre ağırlıklandırmayı yapabiliyoruz. hangisinin bizim için
# önemli olduğu bilgisini (ağırlığı 30 olan) kolayca gösterdik.

# Peki herkesin verdiği puanın ağırlığı aynı mı olmalı??
# Kursu daha çok izleyen ile daha yeni başlayanın vereceği puan (rating) aynı mıdır?
# değildir elbette


####################
# User-Based Weighted Average (kullanıcı temelli ağırlıklı ortalama)
####################

# Kursu izleme oranlarına(progress) göre daha farklı bir ağırlık olmalı
# Kalite metriğimiz progress

df.head()

df.groupby("Progress").agg({"Rating": "mean"})

# Ortalama hesaplama işini hassaslaştırdığımızdan her hassas bir dokunuş
# gerçekleştirdiğimizde ortalamanın hassaslaştığı bilgisi ile ilgileniyoruz.

df.loc[df["Progress"] <= 10, "Rating"].mean() * 22 / 100 + \
    df.loc[(df["Progress"] > 10) & (df["Progress"] <= 45), "Rating"].mean() * 24 / 100 + \
    df.loc[(df["Progress"] > 45) & (df["Progress"] <= 75), "Rating"].mean() * 26 / 100 + \
    df.loc[(df["Progress"] > 75), "Rating"].mean() * 28 / 100



def user_based_weighted_average(dataframe, w1=22, w2=24, w3=26, w4=28):
    return dataframe.loc[dataframe["Progress"] <= 10, "Rating"].mean() * w1 / 100 + \
           dataframe.loc[(dataframe["Progress"] > 10) & (dataframe["Progress"] <= 45), "Rating"].mean() * w2 / 100 + \
           dataframe.loc[(dataframe["Progress"] > 45) & (dataframe["Progress"] <= 75), "Rating"].mean() * w3 / 100 + \
           dataframe.loc[(dataframe["Progress"] > 75), "Rating"].mean() * w4 / 100


user_based_weighted_average(df, 20, 24, 26, 30)


####################
# Weighted Rating (Ağırlıklı derecelendirme)
####################
# time ve user ağırlıklı ortalamaları bir araya getirerek
# tek bir fonksiyon kullanarak hesaplama işlemi gerçekleştireceğiz
def course_weighted_rating(dataframe, time_w=50, user_w=50):
    return time_based_weighted_average(dataframe) * time_w/100 + user_based_weighted_average(dataframe) *user_w/100


course_weighted_rating(df)
course_weighted_rating(df, time_w=40, user_w=60)

# time ve user kalite metriklerine göre daha hassas daha fazla faktörü göz önünde bulunduran bir ortalama hesabı yaptık.
# time ve user dan gelecek ağırlıklara göre rating hesaplandı. social proof u etkileyen metriklere göre hassaslaştırdık.