import requests
from bs4 import BeautifulSoup
import pandas as pd
import time

print("🚀 Starting Web Scraping - All Pages...")
print("="*50)

# List to store all books
all_books = []

# Base URL (page 1 se page 50 tak jayenge)
base_url = "http://books.toscrape.com/catalogue/page-{}.html"

# Counter for pages
page = 1
max_pages = 50  # Total 50 pages hain

while page <= max_pages:
    if page == 1:
        url = "http://books.toscrape.com/index.html"
    else:
        url = base_url.format(page)
    
    print(f"📖 Scraping Page {page}...", end=" ")
    
    try:
        response = requests.get(url)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        
        # Find all books on current page
        books = soup.find_all('article', class_='product_pod')
        
        if not books:
            print("No books found, stopping!")
            break
        
        page_book_count = 0
        
        for book in books:
            # Title
            title = book.h3.a['title']
            
            # Price
            price = book.find('p', class_='price_color').text
            
            # Rating
            rating_class = book.p['class'][1]
            rating_map = {'One': 1, 'Two': 2, 'Three': 3, 'Four': 4, 'Five': 5}
            rating = rating_map.get(rating_class, 0)
            
            # Availability
            availability = book.find('p', class_='instock availability')
            in_stock = "In stock" if availability else "Out of stock"
            
            all_books.append([title, price, rating, in_stock])
            page_book_count += 1
        
        print(f"✅ {page_book_count} books scraped (Total so far: {len(all_books)})")
        
        # Thoda delay to be respectful to the website
        time.sleep(0.5)
        
        page += 1
        
    except Exception as e:
        print(f"❌ Error on page {page}: {e}")
        break

print("\n" + "="*50)
print(f"🎉 SCRAPING COMPLETE!")
print(f"📚 Total Books Scraped: {len(all_books)}")

# Create DataFrame
df = pd.DataFrame(all_books, columns=['Title', 'Price', 'Rating', 'Availability'])

# Save to CSV
df.to_csv('all_books_scraped.csv', index=False)

print(f"📁 File saved as: all_books_scraped.csv")

# Show preview
print("\n🔍 FIRST 10 BOOKS PREVIEW:")
print("="*50)
print(df.head(10).to_string())

# Show some statistics
print("\n" + "="*50)
print("📊 STATISTICS:")
print("="*50)
print(f"Total Unique Books: {len(df)}")
print(f"Average Rating: {df['Rating'].mean():.2f}/5")
print(f"\nRating Distribution:")
print(df['Rating'].value_counts().sort_index())
print(f"\nAvailability:")
print(df['Availability'].value_counts())