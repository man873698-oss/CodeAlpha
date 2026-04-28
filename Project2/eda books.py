import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Set professional style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("Set2")
plt.rcParams['figure.figsize'] = (12, 8)
plt.rcParams['font.size'] = 10

print("="*70)
print("📚 PROFESSIONAL EDA DASHBOARD - BOOKS DATASET")
print("="*70)

# ========== 1. LOAD DATA ==========
print("\n📂 Loading dataset...")
df = pd.read_csv(r'C:\Users\man87\Desktop\codealpha project2\all_books_scraped.csv')

# Clean price
df['Price_Num'] = df['Price'].str.replace('Â£', '').str.replace('£', '').str.strip().astype(float)

print(f"✅ Loaded {len(df)} books successfully!")

# ========== 2. CREATE PROFESSIONAL DASHBOARD ==========
print("\n📊 Creating professional dashboard...")

# Create figure with subplots
fig = plt.figure(figsize=(18, 12))
fig.suptitle('📚 BOOKS DATASET - COMPLETE EDA DASHBOARD', fontsize=20, fontweight='bold', y=0.98)

# Color scheme
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']

# ========== PLOT 1: Rating Distribution (Bar Chart) ==========
ax1 = plt.subplot(2, 3, 1)
rating_counts = df['Rating'].value_counts().sort_index()
bars = ax1.bar(rating_counts.index, rating_counts.values, color=colors[:5], edgecolor='black', linewidth=1.5)
ax1.set_title('⭐ DISTRIBUTION OF BOOK RATINGS', fontsize=14, fontweight='bold')
ax1.set_xlabel('Rating (Stars)', fontsize=12)
ax1.set_ylabel('Number of Books', fontsize=12)
ax1.set_xticks([1, 2, 3, 4, 5])

# Add value labels on bars
for bar, count in zip(bars, rating_counts.values):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5, 
             f'{count}', ha='center', fontsize=11, fontweight='bold')

# Add percentage labels
total = len(df)
for bar, count in zip(bars, rating_counts.values):
    percentage = (count/total)*100
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 15, 
             f'{percentage:.1f}%', ha='center', fontsize=9, color='white', fontweight='bold')

# ========== PLOT 2: Price Distribution (Histogram) ==========
ax2 = plt.subplot(2, 3, 2)
n, bins, patches = ax2.hist(df['Price_Num'], bins=35, edgecolor='black', linewidth=1, 
                              color='#45B7D1', alpha=0.7)
ax2.axvline(df['Price_Num'].mean(), color='#FF6B6B', linestyle='--', linewidth=2.5, 
            label=f'Mean: £{df["Price_Num"].mean():.2f}')
ax2.axvline(df['Price_Num'].median(), color='#4ECDC4', linestyle='--', linewidth=2.5, 
            label=f'Median: £{df["Price_Num"].median():.2f}')
ax2.set_title('💰 PRICE DISTRIBUTION', fontsize=14, fontweight='bold')
ax2.set_xlabel('Price (£)', fontsize=12)
ax2.set_ylabel('Number of Books', fontsize=12)
ax2.legend(loc='upper right', fontsize=10)
ax2.grid(True, alpha=0.3)

# ========== PLOT 3: Average Price by Rating ==========
ax3 = plt.subplot(2, 3, 3)
avg_price_by_rating = df.groupby('Rating')['Price_Num'].mean()
bars = ax3.bar(avg_price_by_rating.index, avg_price_by_rating.values, 
                color=colors, edgecolor='black', linewidth=1.5)
ax3.set_title('💵 AVERAGE PRICE BY RATING', fontsize=14, fontweight='bold')
ax3.set_xlabel('Rating (Stars)', fontsize=12)
ax3.set_ylabel('Average Price (£)', fontsize=12)
ax3.set_xticks([1, 2, 3, 4, 5])

# Add value labels
for bar, price in zip(bars, avg_price_by_rating.values):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
             f'£{price:.2f}', ha='center', fontsize=10, fontweight='bold')

# ========== PLOT 4: Box Plot - Price vs Rating ==========
ax4 = plt.subplot(2, 3, 4)
box = ax4.boxplot([df[df['Rating']==r]['Price_Num'] for r in range(1, 6)], 
                    labels=[1, 2, 3, 4, 5], patch_artist=True)
for patch, color in zip(box['boxes'], colors):
    patch.set_facecolor(color)
ax4.set_title('📦 PRICE VARIATION BY RATING', fontsize=14, fontweight='bold')
ax4.set_xlabel('Rating (Stars)', fontsize=12)
ax4.set_ylabel('Price (£)', fontsize=12)
ax4.grid(True, alpha=0.3)

# ========== PLOT 5: Rating Distribution (Pie Chart) ==========
ax5 = plt.subplot(2, 3, 5)
rating_labels = [f'{r}★ ({rating_counts[r]} books)' for r in rating_counts.index]
explode = [0.05 if i == rating_counts.idxmax() else 0 for i in rating_counts.index]
wedges, texts, autotexts = ax5.pie(rating_counts.values, labels=rating_labels, 
                                     autopct='%1.1f%%', colors=colors, explode=explode,
                                     shadow=True, startangle=90)
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontsize(10)
    autotext.set_fontweight('bold')
ax5.set_title('⭐ RATING DISTRIBUTION (PIE CHART)', fontsize=14, fontweight='bold')

# ========== PLOT 6: Key Metrics Card ==========
ax6 = plt.subplot(2, 3, 6)
ax6.axis('off')
ax6.set_title('📊 KEY METRICS & INSIGHTS', fontsize=14, fontweight='bold', pad=20)

# Create text box with metrics
metrics_text = f"""
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
📚 TOTAL BOOKS ANALYZED
   → {len(df):,} books

⭐ RATING STATISTICS
   → Average Rating: {df['Rating'].mean():.2f}/5 ★
   → Most Common Rating: {df['Rating'].mode()[0]} ★
   → 5-Star Books: {len(df[df['Rating']==5])} ({((len(df[df['Rating']==5])/len(df))*100):.1f}%)
   → 1-Star Books: {len(df[df['Rating']==1])} ({((len(df[df['Rating']==1])/len(df))*100):.1f}%)

💰 PRICE STATISTICS
   → Average Price: £{df['Price_Num'].mean():.2f}
   → Median Price: £{df['Price_Num'].median():.2f}
   → Price Range: £{df['Price_Num'].min():.2f} - £{df['Price_Num'].max():.2f}

🏆 BEST VALUE BOOKS (4-5★, Low Price)
"""
best_value = df[df['Rating'] >= 4].nsmallest(3, 'Price_Num')
for idx, (_, row) in enumerate(best_value.iterrows(), 1):
    metrics_text += f"   {idx}. {row['Title'][:40]}... (★{row['Rating']}, £{row['Price_Num']:.2f})\n"

ax6.text(0.1, 0.95, metrics_text, transform=ax6.transAxes, fontsize=9.5,
         verticalalignment='top', fontfamily='monospace',
         bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

plt.tight_layout()
plt.savefig('books_eda_professional_dashboard.png', dpi=300, bbox_inches='tight', facecolor='white')
plt.show()

print("\n✅ Professional dashboard saved as: books_eda_professional_dashboard.png")

# ========== 3. PRINT DETAILED INSIGHTS ==========
print("\n" + "="*70)
print("📈 DETAILED INSIGHTS & ANALYSIS")
print("="*70)

print("\n🔍 RATING INSIGHTS:")
print(f"   • Average Rating: {df['Rating'].mean():.2f}/5 ★")
print(f"   • Mode Rating: {df['Rating'].mode()[0]} ★")
print(f"   • Median Rating: {df['Rating'].median():.0f} ★")
print(f"   • 5-Star Books: {len(df[df['Rating']==5])} ({((len(df[df['Rating']==5])/len(df))*100):.1f}%)")
print(f"   • 4-5 Star Books: {len(df[df['Rating']>=4])} ({((len(df[df['Rating']>=4])/len(df))*100):.1f}%)")

print("\n💰 PRICE INSIGHTS:")
print(f"   • Average Price: £{df['Price_Num'].mean():.2f}")
print(f"   • Median Price: £{df['Price_Num'].median():.2f}")
print(f"   • Cheapest Book: £{df['Price_Num'].min():.2f}")
print(f"   • Most Expensive: £{df['Price_Num'].max():.2f}")
print(f"   • Price Std Dev: £{df['Price_Num'].std():.2f}")

print("\n📊 PRICE BY RATING:")
for rating in sorted(df['Rating'].unique()):
    avg_price = df[df['Rating']==rating]['Price_Num'].mean()
    count = len(df[df['Rating']==rating])
    print(f"   • {rating}★: £{avg_price:.2f} ({count} books)")

print("\n🏆 TOP 5 BEST VALUE BOOKS (High Rating + Low Price):")
best_value_top5 = df[df['Rating'] >= 4].nsmallest(5, 'Price_Num')
for idx, (_, row) in enumerate(best_value_top5.iterrows(), 1):
    print(f"   {idx}. {row['Title'][:60]}...")
    print(f"      → ★{row['Rating']} | £{row['Price_Num']:.2f}")

print("\n📚 TOP 5 MOST EXPENSIVE BOOKS:")
expensive_top5 = df.nlargest(5, 'Price_Num')
for idx, (_, row) in enumerate(expensive_top5.iterrows(), 1):
    print(f"   {idx}. {row['Title'][:60]}...")
    print(f"      → ★{row['Rating']} | £{row['Price_Num']:.2f}")

# ========== 4. CORRELATION ANALYSIS ==========
print("\n" + "="*70)
print("📈 CORRELATION ANALYSIS")
print("="*70)

# Create correlation data
rating_price_corr = df[['Rating', 'Price_Num']].corr()
print(f"\n   Correlation between Rating and Price: {rating_price_corr.iloc[0,1]:.3f}")
if rating_price_corr.iloc[0,1] > 0:
    print("   → Weak positive correlation (higher rated books tend to be slightly more expensive)")
else:
    print("   → Negative correlation (higher rated books tend to be cheaper)")

# ========== 5. FINAL SUMMARY ==========
print("\n" + "="*70)
print("✅ EDA COMPLETED SUCCESSFULLY!")
print("="*70)
print("\n📁 GENERATED FILES:")
print("   1. books_eda_professional_dashboard.png (High-quality dashboard)")
print("   2. Console output (Detailed insights)")

print("\n💡 KEY TAKEAWAYS FOR YOUR PORTFOLIO:")
print("   • Analyzed 1000+ books using Python (Pandas, Matplotlib, Seaborn)")
print("   • Identified rating distribution and pricing patterns")
print("   • Found best value books (high rating, low price)")
print("   • Created professional 6-chart EDA dashboard")