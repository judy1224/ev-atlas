from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

st.set_page_config(page_title='EV ATLAS | 세계 전기차 시장', layout='wide')
SOURCE = 'https://ember-energy.org/data/monthly-ev-sales-data/'
COLORS = ['#5eead4', '#60a5fa', '#fbbf24', '#a78bfa', '#fb7185', '#94a3b8']
NAMES = {'KOR':'한국','CHN':'중국','USA':'미국','DEU':'독일','JPN':'일본','NOR':'노르웨이','GBR':'영국','FRA':'프랑스','IND':'인도','TUR':'튀르키예','ESP':'스페인','NLD':'네덜란드','ITA':'이탈리아','BEL':'벨기에','BRA':'브라질','VNM':'베트남','SWE':'스웨덴','DNK':'덴마크','FIN':'핀란드','ISL':'아이슬란드','CHL':'칠레','CAN':'캐나다','AUS':'호주','NZL':'뉴질랜드','CHE':'스위스','AUT':'오스트리아','PRT':'포르투갈','POL':'폴란드','IRL':'아일랜드','ISR':'이스라엘','THA':'태국','IDN':'인도네시아','SGP':'싱가포르','MYS':'말레이시아'}

def annualize(raw):
    raw = raw.copy()
    raw.columns = raw.columns.str.strip().str.replace('\ufeff','', regex=False)
    required = ['Area','ISO 3 code','Area type','Date','Drivetrain','Registrations','Continent','Data frequency']
    missing = set(required) - set(raw.columns)
    if missing:
        raise ValueError('필요한 열이 없습니다: ' + ', '.join(sorted(missing)))
    d = raw[required].copy()
    d['date'] = pd.to_datetime(d['Date'], errors='coerce')
    d['value'] = pd.to_numeric(d['Registrations'], errors='coerce')
    d = d[d['Data frequency'].eq('Monthly') & d['Area type'].astype(str).str.strip().eq('Country or economy') & d['date'].notna() & d['value'].ge(0)].copy()
    d['year'] = d['date'].dt.year
    d['month'] = d['date'].dt.month
    d = d[d['year'].between(2019,2025)]
    d['kind'] = d['Drivetrain'].astype(str).str.strip().map({'Electric vehicle (BEV+PHEV)':'ev','All drivetrains':'all','Battery electric':'bev','Plug-in hybrid':'phev'})
    d = d.dropna(subset=['kind','ISO 3 code'])
    d['Continent'] = d['Continent'].fillna('Other')
    keys = ['Area','ISO 3 code','Continent','year','month','kind']
    if d.duplicated(keys).any():
        raise ValueError('중복된 국가·연월·동력원 기록이 있습니다. 원본 확인이 필요합니다.')
    monthly = d.pivot(index=keys[:-1],columns='kind',values='value').reset_index()
    for k in ['ev','all','bev','phev']:
        if k not in monthly: monthly[k] = np.nan
    monthly['ev'] = monthly['ev'].fillna(monthly['bev'] + monthly['phev'])
    valid = monthly['ev'].notna() & monthly['all'].gt(0) & monthly['ev'].le(monthly['all'])
    monthly = monthly[valid].copy()
    annual = monthly.groupby(keys[:4],as_index=False).agg(months=('month','nunique'),sales=('ev','sum'),total=('all','sum'),bev=('bev',lambda x:x.sum(min_count=12)),phev=('phev',lambda x:x.sum(min_count=12)))
    annual = annual[annual['months'].eq(12)].copy()
    annual['share'] = 100*annual['sales']/annual['total']
    annual = annual.sort_values(['ISO 3 code','year'])
    prev = annual[['ISO 3 code','year','sales']].copy()
    prev['year'] += 1
    annual = annual.merge(prev.rename(columns={'sales':'prev'}),on=['ISO 3 code','year'],how='left',validate='one_to_one')
    annual['growth'] = np.where(annual['prev'].gt(0),100*(annual['sales']/annual['prev']-1),np.nan)
    annual['country'] = annual.apply(lambda r:NAMES.get(r['ISO 3 code'],r['Area']),axis=1)
    return annual[annual['year'].between(2020,2025)]

@st.cache_data
def load_data(path):
    return annualize(pd.read_csv(path, low_memory=False))

st.markdown('''<style>
.stApp {background:#0c1728;color:#e6edf7} [data-testid="stSidebar"] {background:#142238;color:#e6edf7} [data-testid="stHeader"] {background:#0c1728} h1,h2,h3,p,li {color:#e6edf7} [data-testid="stMetric"] {background:#172a42;border:1px solid #30445f;border-radius:14px;padding:15px} [data-testid="stMetricLabel"] p,[data-testid="stMetricValue"] {color:#e6edf7} [data-testid="stSidebar"] label p {color:#e6edf7} [data-testid="stCaptionContainer"] p {color:#a8bfd5} .hero {background:linear-gradient(110deg,#16344e,#17263c);padding:24px 30px;border:1px solid #304c65;border-radius:18px;margin-bottom:18px} .hero h1 {color:white;margin:3px 0;font-size:2.6rem} .hero p {color:#b9d5e4;margin:4px 0} .hero small {color:#5eead4;letter-spacing:2px} </style>''', unsafe_allow_html=True)
st.markdown('<div class="hero"><small>GLOBAL ELECTRIC VEHICLE MARKET INTELLIGENCE</small><h1>EV ATLAS</h1><p>세계 전기차 시장 성장과 국가별 경쟁력 분석</p><p>시장 규모 · 보급 수준 · 성장성 | 2020–2025</p><p>핵심 질문: 전기차 시장은 어떻게 성장했고 한국의 시장 위치는 어디인가?</p></div>',unsafe_allow_html=True)
path = Path(__file__).parent / 'ev_sales.csv'
if not path.exists():
    st.error('ev_sales.csv 파일을 app.py와 같은 폴더에 업로드하세요.')
    st.markdown(f'[원본 데이터 다운로드 안내]({SOURCE})')
    st.stop()
try:
    df = load_data(path)
except Exception as e:
    st.error(f'데이터 처리 오류: {e}')
    st.stop()
if df.empty:
    st.warning('12개월의 유효 기록이 있는 국가·연도가 없습니다. 원본 데이터를 확인하세요.')
    st.stop()
with st.sidebar:
    st.header('분석 조건')
    years = sorted(df.year.unique().tolist())
    year = st.select_slider('기준 연도',options=years,value=years[-1])
    regions = sorted(df.Continent.unique())
    selected_regions = st.multiselect('지역 선택 (비우면 전체)',regions)
    base = df[df.Continent.isin(selected_regions)] if selected_regions else df
    opts = sorted(base.country.unique())
    selected = st.multiselect('비교 국가 (비우면 전체)',opts,default=[c for c in ['한국','중국','미국','독일','일본','노르웨이'] if c in opts])
    rank_metric = st.selectbox('지도·순위 지표',['판매 비중','판매량','전년 대비 성장률'])
    st.caption('전기차 = BEV + PHEV. 연도별 12개월 완전 관측만 포함.')
current = base[base.year.eq(year)].copy()
if current.empty:
    st.warning('선택한 지역과 연도의 자료가 없습니다.')
    st.stop()
compare = base[base.country.isin(selected)] if selected else base
now_compare = current[current.country.isin(selected)] if selected else current
if now_compare.empty:
    st.warning('비교 국가에 해당 연도 자료가 없습니다. 다른 국가나 연도를 선택하세요.')
    st.stop()
metric,unit = {'판매 비중':('share','%'),'판매량':('sales','대'),'전년 대비 성장률':('growth','%')}[rank_metric]
labels = {'share':'전기차 판매 비중 (%)','sales':'전기차 등록 대수','growth':'전년 대비 성장률 (%)','country':'국가','year':'연도','Continent':'대륙'}

def show(fig,height=390):
    fig.update_layout(template='plotly_dark',paper_bgcolor='#0c1728',plot_bgcolor='#0c1728',font=dict(color='#dbeafe',size=13),height=height,margin=dict(l=12,r=12,t=24,b=12),legend_title_text='')
    fig.update_xaxes(gridcolor='#26384d', tickfont=dict(color='#c7d8e9'), title_font=dict(color='#dbeafe'))
    fig.update_yaxes(gridcolor='#26384d', tickfont=dict(color='#c7d8e9'), title_font=dict(color='#dbeafe'))
    st.plotly_chart(fig,use_container_width=True)

st.caption(f'{year}년 | 지역 필터 내 12개월 완전 관측 국가 기준 (세계 전체 합계 아님). 비교 국가 필터는 03–06 및 장기 시장 추이에 적용됩니다.')
a,b,c,d = st.columns(4)
a.metric('분석 국가',f'{len(current)}개')
b.metric('전기차 등록 합계',f'{current.sales.sum()/1e6:,.2f}백만 대')
c.metric('가중 판매 비중',f'{100*current.sales.sum()/current.total.sum():.1f}%')
kor = current[current['ISO 3 code'].eq('KOR')]
d.metric('한국 판매 비중',f'{kor.share.iloc[0]:.1f}%' if len(kor) else '자료 없음')
leader = current.loc[current.sales.idxmax()]
penetration = current.loc[current.share.idxmax()]
st.info(f'시장 규모 1위: {leader.country} ({leader.sales:,.0f}대) · 시장 침투율 1위: {penetration.country} ({penetration.share:.1f}%)')
if len(kor):
    k = kor.iloc[0]
    rank = int((current.sales > k.sales).sum()+1)
    growth_text = f'{k.growth:+.1f}%' if pd.notna(k.growth) else '자료 없음'
    st.caption(f'한국: 등록 대수 {k.sales:,.0f}대 (선택 지역 내 {rank}위) · 전년 대비 {growth_text}')
left,right = st.columns([1.25,1])
with left:
    st.subheader('01 | 세계 전기차 시장 지도')
    q = current.dropna(subset=[metric])
    if not q.empty:
        show(px.choropleth(q,locations='ISO 3 code',color=metric,hover_name='country',labels=labels,color_continuous_scale='Tealgrn' if metric!='growth' else 'RdBu',color_continuous_midpoint=0 if metric=='growth' else None,hover_data={'sales':':,.0f','share':':.1f','ISO 3 code':False}).update_geos(bgcolor='#0c1728',showland=True,landcolor='#26384d',showocean=True,oceancolor='#0c1728',showcountries=True,countrycolor='#496178',showframe=False,projection_type='natural earth'))
    else: st.info('해당 지표의 자료가 없습니다.')
with right:
    st.subheader('02 | 국가별 상위 12개 시장')
    q = current.dropna(subset=[metric]).nlargest(12,metric).sort_values(metric)
    if not q.empty:
        show(px.bar(q,x=metric,y='country',orientation='h',labels=labels,color=metric,color_continuous_scale='Tealgrn').update_layout(coloraxis_showscale=False))
    else: st.info('해당 지표의 자료가 없습니다.')
left,right = st.columns(2)
with left:
    st.subheader('03 | 비교 국가별 보급 추이')
    trend = compare[compare.year.le(year)]
    trend_metric=st.radio('추이 지표',['판매 비중','판매량'],horizontal=True,key='trend_metric')
    show(px.line(trend.sort_values('year'),x='year',y='share' if trend_metric=='판매 비중' else 'sales',color='country',markers=True,labels=labels,color_discrete_sequence=COLORS))
with right:
    st.subheader('04 | 보급 수준과 시장 성장률')
    q = now_compare.dropna(subset=['growth']).copy()
    if not q.empty:
        show(px.scatter(q,x='share',y='growth',size='sales',color='country',hover_name='country',size_max=45,labels=labels,color_discrete_sequence=COLORS).add_hline(y=0,line_dash='dot',line_color='#94a3b8'))
        if len(q)>=3 and q.share.nunique()>1 and q.growth.nunique()>1: st.caption(f'선택 국가 Pearson 상관계수 r = {q.share.corr(q.growth):.2f} (인과관계 아님)')
    else: st.info('전년 자료가 있는 국가가 없습니다.')
left,right = st.columns(2)
with left:
    st.subheader('05 | 국가별·연도별 시장 침투율')
    heat = compare[compare.year.le(year)].pivot(index='country',columns='year',values='share')
    show(px.imshow(heat,aspect='auto',color_continuous_scale='Tealgrn',labels={'color':'판매 비중 (%)','x':'연도','y':'국가'}),max(350,min(900,100+22*len(heat))))
with right:
    st.subheader('06 | BEV와 PHEV 구성')
    mix = now_compare.dropna(subset=['bev','phev']).copy()
    mix = mix[(mix.bev+mix.phev).gt(0)]
    if not mix.empty:
        mix['BEV'] = 100*mix.bev/(mix.bev+mix.phev)
        mix['PHEV'] = 100-mix.BEV
        show(px.bar(mix.sort_values('BEV'),x=['BEV','PHEV'],y='country',orientation='h',barmode='stack',labels={'value':'전기차 내 비중 (%)','variable':'유형','country':'국가'},color_discrete_sequence=['#2dd4bf','#60a5fa']))
    else: st.info('BEV/PHEV 각각의 12개월 기록이 있는 국가가 없습니다.')
st.subheader('07 | 동일 국가 기준 장기 시장 성장')
period = compare[compare.year.le(year)]
period_years = list(range(2020,year+1))
complete = period.groupby('ISO 3 code').year.nunique()
cohort = period[period['ISO 3 code'].isin(complete[complete.eq(len(period_years))].index)]
if not cohort.empty:
    long = cohort.groupby('year',as_index=False).agg(sales=('sales','sum'),total=('total','sum'))
    long['share'] = 100*long.sales/long.total
    show(px.bar(long,x='year',y='sales',labels=labels,color_discrete_sequence=['#2dd4bf'],hover_data={'share':':.1f'}),330)
    first,last=long.iloc[0],long.iloc[-1]
    growth_note = f' · {year}년 등록 대수는 2020년의 {last.sales/first.sales:.2f}배' if first.sales>0 else ''
    st.caption(f'2020~{year}년 모두 12개월 관측된 동일 {cohort["ISO 3 code"].nunique()}개 비교 국가만 집계{growth_note}. 국가 수 증가에 따른 착시를 줄였습니다.')
else: st.info('전 기간 완전 관측된 동일 국가가 없습니다.')
with st.expander('분석 방법 · 데이터 출처 · 한계',expanded=True):
    st.markdown(f'''- 출처: [Ember, Monthly EV Sales Data]({SOURCE}) (CC BY 4.0)
- 전기차: 순수 전기차(BEV)와 플러그인 하이브리드(PHEV). 일반 하이브리드 제외.
- 판매량은 주로 신차 등록 대수이며, 일부 국가의 원자료 정의 차이가 있을 수 있음.
- 연간 판매 비중 = 연간 전기차 등록 합계 ÷ 연간 전체 신차 등록 합계 × 100. 국가별 비중을 단순 평균하지 않음.
- 성장률 = (올해 판매량 ÷ 전년 판매량 − 1) × 100. 전년 자료가 없거나 0이면 미표시.
- 원본에서 월별 자료만 사용하고 분기별 자료는 제외. 2026년은 미완료 연도이므로 제외.\n- 세계·EU 등 지역 합계를 국가 합계에 중복 포함하지 않음. 12개월 완전 관측 국가만 사용하므로 연도별 대상 국가가 다를 수 있음.
- 시장 경쟁력은 판매 규모·보급률·성장률로 제한하며, 제조 기술력·수출 경쟁력을 직접 의미하지 않음.
- 장기 시장 성장 그래프는 동일 국가만 비교하고, 그 외 연도별 지표의 관측 국가 구성은 달라질 수 있음.\n- 일부 국가에서는 PHEV가 별도 분류되지 않을 수 있으며, 국가별 통계 정의 및 개정 가능성에 유의.''')
with st.expander('선택 연도 집계 데이터'):
    st.dataframe(now_compare[['country','year','sales','total','share','growth']],use_container_width=True,hide_index=True)
