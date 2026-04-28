import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

# Set professional style (FIXED)
try:
    plt.style.use('seaborn-darkgrid')
except:
    try:
        plt.style.use('seaborn-v0_8-darkgrid')
    except:
        plt.style.use('ggplot')  # fallback style

sns.set_theme(style="whitegrid")
plt.rcParams['figure.figsize'] = (14, 8)
plt.rcParams['font.size'] = 11
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['legend.fontsize'] = 10

print("="*70)
print("📊 PERFECT DATA VISUALIZATION DASHBOARD - BOOKS DATASET")
print("="*70)

# Load data
df = pd.read_csv(r'C:\\Users\\man87\\Desktop\\codealpha project3\\all_books_scraped.csv')
df['Price_Num'] = df['Price'].str.replace('Â£', '').str.replace('£', '').str.strip().astype(float)
df['Price_Category'] = pd.cut(df['Price_Num'], bins=[0, 20, 30, 40, 50, 200], 
                                labels=['Budget <£20', 'Economy £20-30', 
                                       'Standard £30-40', 'Premium £40-50', 
                                       'Luxury >£50'])
df['Title_Length'] = df['Title'].str.len()

print(f"✅ Loaded {len(df)} books")

# ========== CREATE PERFECT DASHBOARD ==========
fig = plt.figure(figsize=(22, 18))
fig.patch.set_facecolor('#F8F9FA')

# Main title
fig.suptitle('📚 BOOKS DATASET - PROFESSIONAL DATA VISUALIZATION DASHBOARD', 
             fontsize=24, fontweight='bold', color='#2C3E50', y=0.98)

# Professional color palette
main_color = '#3498DB'
secondary_color = '#E74C3C'
success_color = '#2ECC71'
warning_color = '#F39C12'
colors = ['#3498DB', '#E74C3C', '#2ECC71', '#F39C12', '#9B59B6', '#1ABC9C', '#E67E22', '#34495E']

# ========== PLOT 1: Rating Distribution ==========
ax1 = plt.subplot(3, 4, 1)
rating_counts = df['Rating'].value_counts().sort_index()
bars = ax1.bar(rating_counts.index, rating_counts.values, 
                color=plt.cm.Blues(np.linspace(0.4, 0.9, 5)),
                edgecolor='#2C3E50', linewidth=1.2)
ax1.set_title('⭐ Ratings Distribution', fontsize=13, fontweight='bold')
ax1.set_xlabel('Star Rating', fontsize=11)
ax1.set_ylabel('Number of Books', fontsize=11)
for bar, count in zip(bars, rating_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 3, 
             str(count), ha='center', fontsize=9, fontweight='bold')
    if count > 10:
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 15, 
                 f'{count/len(df)*100:.1f}%', ha='center', fontsize=8, color='white', fontweight='bold')

# ========== PLOT 2: Price Distribution ==========
ax2 = plt.subplot(3, 4, 2)
sns.histplot(df['Price_Num'], bins=35, kde=True, color=main_color, ax=ax2, alpha=0.7)
ax2.axvline(df['Price_Num'].mean(), color=secondary_color, linestyle='--', linewidth=2, 
            label=f'Mean: £{df["Price_Num"].mean():.2f}')
ax2.axvline(df['Price_Num'].median(), color=success_color, linestyle='--', linewidth=2, 
            label=f'Median: £{df["Price_Num"].median():.2f}')
ax2.set_title('💰 Price Distribution', fontsize=13, fontweight='bold')
ax2.set_xlabel('Price (£)', fontsize=11)
ax2.set_ylabel('Frequency', fontsize=11)
ax2.legend(loc='upper right', frameon=True, fancybox=True)

# ========== PLOT 3: Avg Price by Rating ==========
ax3 = plt.subplot(3, 4, 3)
avg_price = df.groupby('Rating')['Price_Num'].mean()
bars = ax3.bar(avg_price.index, avg_price.values, color=plt.cm.Reds(np.linspace(0.4, 0.9, 5)),
                edgecolor='#2C3E50', linewidth=1.2)
ax3.set_title('💵 Average Price by Rating', fontsize=13, fontweight='bold')
ax3.set_xlabel('Star Rating', fontsize=11)
ax3.set_ylabel('Average Price (£)', fontsize=11)
for bar, price in zip(bars, avg_price.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'£{price:.2f}', ha='center', fontsize=9, fontweight='bold')

# ========== PLOT 4: Rating vs Price Scatter ==========
ax4 = plt.subplot(3, 4, 4)
np.random.seed(42)
rating_jitter = df['Rating'] + np.random.normal(0, 0.08, len(df))
scatter = ax4.scatter(rating_jitter, df['Price_Num'], c=df['Price_Num'], 
                       cmap='viridis', alpha=0.6, s=40, edgecolors='#2C3E50', linewidth=0.3)
z = np.polyfit(df['Rating'], df['Price_Num'], 1)
p = np.poly1d(z)
ax4.plot([1, 5], [p(1), p(5)], color=secondary_color, linewidth=2.5, 
         linestyle='--', label=f'Trend (slope: {z[0]:.2f})')
ax4.set_title('📈 Rating vs Price Relationship', fontsize=13, fontweight='bold')
ax4.set_xlabel('Star Rating', fontsize=11)
ax4.set_ylabel('Price (£)', fontsize=11)
ax4.set_xticks([1, 2, 3, 4, 5])
ax4.legend()
plt.colorbar(scatter, ax=ax4, label='Price (£)', shrink=0.7)

# ========== PLOT 5: Box Plot ==========
ax5 = plt.subplot(3, 4, 5)
box_data = [df[df['Rating']==r]['Price_Num'] for r in range(1, 6)]
bp = ax5.boxplot(box_data, labels=['1★', '2★', '3★', '4★', '5★'], patch_artist=True)
for patch, color in zip(bp['boxes'], plt.cm.Set2(np.linspace(0.2, 0.8, 5))):
    patch.set_facecolor(color)
ax5.set_title('📦 Price Range by Rating', fontsize=13, fontweight='bold')
ax5.set_xlabel('Star Rating', fontsize=11)
ax5.set_ylabel('Price (£)', fontsize=11)
ax5.grid(True, alpha=0.3, axis='y')

# ========== PLOT 6: Price Categories ==========
ax6 = plt.subplot(3, 4, 6)
price_counts = df['Price_Category'].value_counts()
colors_pie = [main_color, secondary_color, success_color, warning_color, '#9B59B6']
wedges, texts, autotexts = ax6.pie(price_counts.values, labels=price_counts.index,
                                     autopct='%1.1f%%', colors=colors_pie,
                                     shadow=True, startangle=90, explode=(0.05, 0, 0, 0, 0))
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(9)
    autotext.set_fontweight('bold')
ax6.set_title('🏷️ Price Category Breakdown', fontsize=13, fontweight='bold')

# ========== PLOT 7: Title Length ==========
ax7 = plt.subplot(3, 4, 7)
sns.histplot(df['Title_Length'], bins=35, kde=True, color=warning_color, ax=ax7, alpha=0.7)
ax7.axvline(df['Title_Length'].mean(), color=secondary_color, linestyle='--', linewidth=2,
            label=f'Mean: {df["Title_Length"].mean():.1f}')
ax7.axvline(df['Title_Length'].median(), color=success_color, linestyle='--', linewidth=2,
            label=f'Median: {df["Title_Length"].median():.0f}')
ax7.set_title('📏 Title Length Distribution', fontsize=13, fontweight='bold')
ax7.set_xlabel('Characters', fontsize=11)
ax7.set_ylabel('Frequency', fontsize=11)
ax7.legend()

# ========== PLOT 8: Correlation Heatmap ==========
ax8 = plt.subplot(3, 4, 8)
corr_matrix = df[['Rating', 'Price_Num', 'Title_Length']].corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
            square=True, linewidths=1, fmt='.3f', ax=ax8,
            cbar_kws={"shrink": 0.8})
ax8.set_title('📊 Correlation Matrix', fontsize=13, fontweight='bold')

# ========== PLOT 9: Cumulative Distribution ==========
ax9 = plt.subplot(3, 4, 9)
sorted_prices = np.sort(df['Price_Num'])
cumulative_pct = np.arange(1, len(sorted_prices) + 1) / len(sorted_prices) * 100
ax9.plot(sorted_prices, cumulative_pct, linewidth=2.5, color=main_color)
ax9.fill_between(sorted_prices, cumulative_pct, alpha=0.3, color=main_color)
ax9.axhline(y=50, color=secondary_color, linestyle='--', linewidth=1.5, label='50% of books')
ax9.axvline(x=df['Price_Num'].median(), color=success_color, linestyle='--', linewidth=1.5,
            label=f'Median: £{df["Price_Num"].median():.2f}')
ax9.set_title('📈 Cumulative Distribution', fontsize=13, fontweight='bold')
ax9.set_xlabel('Price (£)', fontsize=11)
ax9.set_ylabel('Cumulative % of Books', fontsize=11)
ax9.legend(loc='lower right')

# ========== PLOT 10: Rating Horizontal Bar ==========
ax10 = plt.subplot(3, 4, 10)
rating_pct = df['Rating'].value_counts().sort_index() / len(df) * 100
bars = ax10.barh(rating_pct.index, rating_pct.values, color=plt.cm.Purples(np.linspace(0.4, 0.9, 5)))
ax10.set_title('📊 Rating Percentage', fontsize=13, fontweight='bold')
ax10.set_xlabel('Percentage (%)', fontsize=11)
ax10.set_ylabel('Star Rating', fontsize=11)
for bar, pct in zip(bars, rating_pct.values):
    ax10.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height()/2, 
             f'{pct:.1f}%', va='center', fontsize=9, fontweight='bold')

# ========== PLOT 11: Summary Stats Table ==========
ax11 = plt.subplot(3, 4, 11)
ax11.axis('off')
ax11.set_title('📋 Key Statistics', fontsize=13, fontweight='bold', pad=10)

stats_text = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📚 TOTAL BOOKS: {len(df):,}

⭐ AVERAGE RATING: {df['Rating'].mean():.2f}/5
⭐ MOST COMMON: {df['Rating'].mode()[0]}★ ({rating_counts[df['Rating'].mode()[0]]} books)
⭐ 5-STAR BOOKS: {len(df[df['Rating']==5])} ({len(df[df['Rating']==5])/len(df)*100:.1f}%)

💰 AVERAGE PRICE: £{df['Price_Num'].mean():.2f}
💰 MEDIAN PRICE: £{df['Price_Num'].median():.2f}
💰 PRICE RANGE: £{df['Price_Num'].min():.2f} - £{df['Price_Num'].max():.2f}

📏 AVG TITLE LENGTH: {df['Title_Length'].mean():.1f} chars
📏 LONGEST TITLE: {df['Title_Length'].max()} chars

📈 RATING-PRICE CORRELATION: {corr_matrix.loc['Rating', 'Price_Num']:.3f}
"""

ax11.text(0.05, 0.95, stats_text, transform=ax11.transAxes, fontsize=9,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='#F0F0F0', alpha=0.8))

# ========== PLOT 12: Violin Plot ==========
ax12 = plt.subplot(3, 4, 12)
violin_data = [df[df['Rating']==r]['Price_Num'].dropna() for r in range(1, 6)]
parts = ax12.violinplot(violin_data, positions=[1, 2, 3, 4, 5], showmeans=True, showmedians=True)
for i, pc in enumerate(parts['bodies']):
    pc.set_facecolor(colors[i % len(colors)])
    pc.set_alpha(0.7)
ax12.set_title('🎻 Price Distribution (Violin Plot)', fontsize=13, fontweight='bold')
ax12.set_xlabel('Star Rating', fontsize=11)
ax12.set_ylabel('Price (£)', fontsize=11)
ax12.set_xticks([1, 2, 3, 4, 5])
ax12.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('books_dashboard_perfect.png', dpi=350, bbox_inches='tight', facecolor='#F8F9FA')
plt.show()

print("\n✅ Perfect dashboard saved: books_dashboard_perfect.png")

# ========== EXTRA: Beautiful Word Cloud ==========
print("\n📝 Creating enhanced word cloud...")

all_titles = ' '.join(df['Title'].astype(str))
wordcloud = WordCloud(width=1600, height=800,
                      background_color='white',
                      colormap='viridis',
                      max_words=150,
                      contour_width=2,
                      contour_color='#3498DB',
                      random_state=42,
                      collocations=False).generate(all_titles)

plt.figure(figsize=(18, 9))
plt.imshow(wordcloud, interpolation='bilinear')
plt.axis('off')
plt.title('📚 BOOK TITLES WORD CLOUD', fontsize=20, fontweight='bold', color='#2C3E50', pad=20)
plt.tight_layout()
plt.savefig('books_wordcloud_perfect.png', dpi=350, bbox_inches='tight', facecolor='white')
plt.show()

print("✅ Perfect word cloud saved: books_wordcloud_perfect.png")

print("\n" + "="*70)
print("✅ PERFECT VISUALIZATION COMPLETED!")
print("="*70)
print("\n📁 GENERATED FILES:")
print("   1. books_dashboard_perfect.png (12-chart professional dashboard)")
print("   2. books_wordcloud_perfect.png (Enhanced word cloud)")