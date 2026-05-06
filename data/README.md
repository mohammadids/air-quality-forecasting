# Data Notes

The generated project data comes from OpenAQ.

- Default station: Torino - Rubino
- OpenAQ location ID: 8541
- Default time range: 2024-01-01 to 2025-12-31
- Main target pollutant: PM2.5
- Comparison pollutants: PM10, NO2, O3

The default pipeline downloads from the official OpenAQ AWS archive so the project can be reproduced without committing an API key. Direct OpenAQ API v3 collection is also supported when `OPENAQ_API_KEY` is available in `.env`.

Raw and processed CSV files are included because they are small enough for this portfolio project and make the analysis easy to review.
