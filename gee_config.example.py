import ee

PROJECT_ID = "YOUR_GOOGLE_CLOUD_PROJECT_ID"

def initialize_gee():
    ee.Initialize(project=PROJECT_ID)

if __name__ == "__main__":
    ee.Authenticate()
    initialize_gee()