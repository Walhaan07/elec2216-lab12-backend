# ELEC 2216 Lab 12 Backend

Java servlet-style backend for IBM Code Engine.

## Endpoints

- `/` checks if the backend is running.
- `/transfer?source=mobile&x=1&y=2&z=3` saves accelerometer readings to IBM Cloudant.
- `/predict?w=10&n=5` reads the latest W records and predicts y at time t+N.

## Required IBM Code Engine environment variables

Set these in the Code Engine application:

```text
CLOUDANT_URL=https://your-cloudant-url
CLOUDANT_APIKEY=your-cloudant-api-key
CLOUDANT_DB=accelerometer_data
```

Do not commit your real API key to GitHub.

## Build

This project is intended to be deployed to IBM Code Engine using the Dockerfile.
