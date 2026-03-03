import numpy as np
import pandas as pd
from datetime import datetime, timedelta

class FXExposureGenerator:
    """
    Simulates corporate Treasury FX exposures using Geometric Brownian Motion 
    for spot rates and Poisson/Log-Normal distributions for business volume.
    """
    def __init__(self, entities, currencies, start_date='2023-01-01', days=365):
        self.entities = entities
        self.currencies = currencies
        self.start_date = datetime.strptime(start_date, '%Y-%m-%d')
        self.days = days
        self.target_hedge_ratio = 0.70 # Default policy is to hedge 70% of exposure
        
    def generate_spot_rates(self):
        # Simulating FX Market behavior (The Weather) using GBM
        np.random.seed(42)
        dates = [self.start_date + timedelta(days=i) for i in range(self.days)]
        rates = []
        
        # Simulating USD, EUR, JPY against PHP
        for curr in self.currencies:
            mu = 0.02 if curr == 'USD' else 0.01 # Drift (Interest rate differential)
            sigma = 0.05 if curr == 'USD' else 0.08 # Volatility (Market noise)
            s0 = 55.0 if curr == 'USD' else 60.0 # Starting Spot Rate
            
            # Geometric Brownian Motion Calculation
            path = [s0]
            for _ in range(1, self.days):
                st = path[-1] * np.exp((mu - 0.5 * sigma**2) * (1/365) + sigma * np.sqrt(1/365) * np.random.normal())
                path.append(st)
                
            rates.append(pd.DataFrame({'valuation_date': dates, 'currency': curr, 'spot_rate': path}))
            
        return pd.concat(rates, ignore_index=True)

    def generate_exposures(self):
        # Simulating Business Transactions (The Invoices)
        np.random.seed(123)
        dates = [self.start_date + timedelta(days=i) for i in range(self.days)]
        data = []
        
        for date in dates:
            for entity in self.entities:
                for curr in self.currencies:
                    # Poisson: How many invoices today? (Avg 3)
                    num_transactions = np.random.poisson(lam=3) 
                    if num_transactions == 0: continue
                    
                    # Log-Normal: How big are the invoices?
                    amounts = np.random.lognormal(mean=10, sigma=1.5, size=num_transactions)
                    
                    for amount in amounts:
                        gross_exposure = round(amount, 2)
                        # Applying the Hedge Policy
                        hedge_notional = round(gross_exposure * self.target_hedge_ratio, 2)
                        net_exposure = gross_exposure - hedge_notional
                        
                        # Calculating Value at Risk (VaR 95)
                        implied_vol = 0.05 
                        var_95 = round(1.65 * implied_vol * net_exposure, 2)
                        
                        data.append({
                            'valuation_date': date,
                            'legal_entity': entity,
                            'currency': curr,
                            'gross_exposure_fc': gross_exposure,
                            'hedge_notional_fc': hedge_notional,
                            'net_exposure_fc': net_exposure,
                            'var_95_fc': var_95,
                            'maturity_bucket': np.random.choice(['1M', '3M', '6M'])
                        })
        return pd.DataFrame(data)

# If this script is run directly, execute the generation
if __name__ == "__main__":
    generator = FXExposureGenerator(
        entities=['TechCorp', 'AgriCo', 'FinServe'], 
        currencies=['USD', 'EUR', 'JPY']
    )
    
    # 1. Generate Rates
    rates_df = generator.generate_spot_rates()
    # 2. Generate Exposures
    exposures_df = generator.generate_exposures()
    
    # 3. Merge them together
    final_df = pd.merge(exposures_df, rates_df, on=['valuation_date', 'currency'], how='left')
    
    # 4. Save to the processed folder
    final_df.to_csv('../data/processed/final_synthetic_treasury_data.csv', index=False)
    print("Dataset successfully generated and saved to data/processed/")