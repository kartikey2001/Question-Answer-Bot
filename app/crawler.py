"""
Web crawler module for collecting website pages.
"""
import requests
from urllib.parse import urljoin, urlparse
from typing import Set, List, Optional
import time
import os


class WebCrawler:
    """Crawls a website and collects all accessible pages."""
    
    def __init__(self, base_url: str, max_pages: int = 50, delay: float = 1.0):
        """
        Initialize the crawler.
        
        Args:
            base_url: Starting URL to crawl
            max_pages: Maximum number of pages to crawl
            delay: Delay between requests in seconds (be polite!)
        """
        self.base_url = base_url.rstrip('/')
        self.domain = urlparse(base_url).netloc
        self.max_pages = max_pages
        self.delay = delay
        
        self.visited_urls: Set[str] = set()
        self.to_visit: List[str] = [base_url]
        self.crawled_pages: List[dict] = []  # Store {url, title, html}
        
    def is_valid_url(self, url: str) -> bool:
        """Check if URL belongs to the same domain and is valid."""
        parsed = urlparse(url)
        
        # Only crawl same domain
        if parsed.netloc != self.domain:
            return False
            
        # Skip common non-content URLs
        skip_extensions = {'.pdf', '.jpg', '.jpeg', '.png', '.gif', '.zip', '.exe'}
        if any(url.lower().endswith(ext) for ext in skip_extensions):
            return False
        
        # Skip login, signup, cart, checkout, and unrelated sections
        url_lower = url.lower()
        skip_keywords = [
            '/login', '/signin', '/sign-in',
            '/signup', '/sign-up', '/register', '/registration',
            '/cart', '/checkout', '/payment', '/billing',
            '/account', '/profile', '/settings', '/admin',
            '/api/', '/ajax/', '/_next/', '/static/'
        ]
        if any(keyword in url_lower for keyword in skip_keywords):
            return False
            
        return True
    
    def get_links_from_html(self, html_content: str, current_url: str) -> Set[str]:
        """Extract all links from HTML content."""
        from bs4 import BeautifulSoup
        
        soup = BeautifulSoup(html_content, 'html.parser')
        links = set()
        
        for tag in soup.find_all('a', href=True):
            href = tag['href']
            # Convert relative URLs to absolute
            absolute_url = urljoin(current_url, href)
            # Remove fragments (#section)
            absolute_url = absolute_url.split('#')[0]
            
            if self.is_valid_url(absolute_url):
                links.add(absolute_url)
        
        return links
    
    def extract_title(self, html_content: str) -> str:
        """Extract page title from HTML content."""
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html_content, 'html.parser')
        
        # Try to get title tag
        title_tag = soup.find('title')
        if title_tag:
            return title_tag.get_text().strip()
        
        # Fallback to h1 if no title
        h1_tag = soup.find('h1')
        if h1_tag:
            return h1_tag.get_text().strip()
        
        return "No title found"
    
    def crawl_page(self, url: str) -> Optional[dict]:
        """
        Download a single page and return its data.
        
        Returns:
            Dictionary with 'url', 'title', and 'html' keys, or None if failed
        """
        try:
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            }
            response = requests.get(url, headers=headers, timeout=10)
            response.raise_for_status()
            
            # Only process HTML content
            content_type = response.headers.get('Content-Type', '').lower()
            if 'text/html' in content_type:
                html_content = response.text
                title = self.extract_title(html_content)
                
                return {
                    'url': url,
                    'title': title,
                    'html': html_content
                }
            return None
            
        except requests.RequestException as e:
            print(f"Error crawling {url}: {e}")
            return None
    
    def crawl(self) -> List[dict]:
        """
        Start crawling from the base URL.
        
        Returns:
            List of dictionaries with 'url' and 'content' keys
        """
        print(f"Starting crawl of {self.base_url}")
        print(f"Max pages: {self.max_pages}, Delay: {self.delay}s")
        
        while self.to_visit and len(self.visited_urls) < self.max_pages:
            # Get next URL to visit
            current_url = self.to_visit.pop(0)
            
            # Skip if already visited
            if current_url in self.visited_urls:
                continue
            
            print(f"Crawling [{len(self.visited_urls) + 1}/{self.max_pages}]: {current_url}")
            
            # Visit the page
            page_data = self.crawl_page(current_url)
            
            if page_data:
                # Store the page with URL, title, and raw HTML
                self.crawled_pages.append({
                    'url': page_data['url'],
                    'title': page_data['title'],
                    'html': page_data['html']
                })
                
                # Extract links for further crawling
                new_links = self.get_links_from_html(page_data['html'], current_url)
                
                # Add new links to visit queue
                for link in new_links:
                    if link not in self.visited_urls:
                        self.to_visit.append(link)
            
            # Mark as visited
            self.visited_urls.add(current_url)
            
            # Be polite - wait between requests
            if len(self.visited_urls) < self.max_pages:
                time.sleep(self.delay)
        
        print(f"\nCrawl complete! Visited {len(self.visited_urls)} pages")
        return self.crawled_pages
    
    def print_crawled_urls(self):
        """Print list of all crawled URLs with their titles."""
        print("\n" + "="*80)
        print("CRAWLED PAGES SUMMARY")
        print("="*80)
        print(f"Total pages crawled: {len(self.crawled_pages)}\n")
        
        for i, page in enumerate(self.crawled_pages, 1):
            print(f"{i}. {page['url']}")
            print(f"   Title: {page['title']}")
            print()
        
        print("="*80)
    
    def save_to_files(self, output_dir: str = "data"):
        """Save crawled HTML content to files."""
        os.makedirs(output_dir, exist_ok=True)
        
        for i, page in enumerate(self.crawled_pages):
            filename = f"{output_dir}/page_{i+1}.html"
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(page['html'])
            print(f"Saved: {filename} (Title: {page['title']})")
        
        print(f"\nSaved {len(self.crawled_pages)} pages to {output_dir}/")


if __name__ == "__main__":
    # Example usage
    crawler = WebCrawler(
        base_url="https://example.com",
        max_pages=10,
        delay=1.0
    )
    
    pages = crawler.crawl()
    crawler.print_crawled_urls()  # Print list of crawled URLs
    crawler.save_to_files()

