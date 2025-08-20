import os
import ssl
import urllib.request

# Path to the certificate bundle
def download_certificate():
    cert_file = os.path.join(os.path.dirname(ssl.__file__), 'cacert.pem')

    # Download the certificate bundle from certifi
    url = 'https://curl.se/ca/cacert.pem'
    urllib.request.urlretrieve(url, cert_file)

    print(f"Certificates installed at: {cert_file}")


if __name__=="__main__":
    download_certificate()
