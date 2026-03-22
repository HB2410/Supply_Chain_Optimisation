import pandas as pd
import numpy as np
import math

ORDERING_COST = 1000
HOLDING_COST_PCT = 0.20 

print("Loading data for simulation:")
raw_df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding='latin1')
raw_df['Order_Date'] = pd.to_datetime(raw_df['order date (DateOrders)']).dt.date

demand_df = pd.read_csv("Aggregated_Daily_Demand.csv")
demand_df['Order_Date'] = pd.to_datetime(demand_df['Order_Date'])

categories = demand_df['Category Name'].unique()
simulation_results = []

print(f"Running simulation for {len(categories)} categories:")

for category in categories:
    cat_raw = raw_df[raw_df['Category Name'] == category]
    cat_demand = demand_df[demand_df['Category Name'] == category].sort_values('Order_Date')
    
    if len(cat_demand) <= 30:
        continue
        
    unit_price = cat_raw['Product Price'].mean()
    if pd.isna(unit_price) or unit_price == 0:
        continue
        
    avg_lead_time = cat_raw['Days for shipping (real)'].mean()
    std_lead_time = cat_raw['Days for shipping (real)'].std()
    
    if pd.isna(std_lead_time): std_lead_time = 0

    train_demand = cat_demand.iloc[:-30]['Total_Daily_Demand']
    test_demand = cat_demand.iloc[-30:]['Total_Daily_Demand'].values

    avg_daily_demand = train_demand.mean()
    std_daily_demand = train_demand.std()
    if pd.isna(std_daily_demand): std_daily_demand = 0
    annual_demand = avg_daily_demand * 365
    
    if annual_demand == 0:
        continue

    H_annual = unit_price * HOLDING_COST_PCT  
    H_daily = H_annual / 365
    
    try:
        EOQ = math.sqrt((2 * annual_demand * ORDERING_COST) / H_annual)
        
        variance_demand = std_daily_demand ** 2
        variance_lead_time = std_lead_time ** 2
        safety_stock = 1.65 * math.sqrt((avg_lead_time * variance_demand) + ((avg_daily_demand**2) * variance_lead_time))
        ROP = (avg_daily_demand * avg_lead_time) + safety_stock
    except Exception as e:
        continue 

    def simulate_naive_strategy(demand_array, initial_inventory):
        inventory = initial_inventory
        total_holding_cost = 0
        total_ordering_cost = 0
        for day, daily_demand in enumerate(demand_array):
            if day % 7 == 0: 
                order_qty = avg_daily_demand * 7
                inventory += order_qty
                total_ordering_cost += ORDERING_COST
            inventory = max(0, inventory - daily_demand)
            total_holding_cost += inventory * H_daily
        return total_holding_cost + total_ordering_cost

    def simulate_optimized_strategy(demand_array, initial_inventory):
        inventory = initial_inventory
        total_holding_cost = 0
        total_ordering_cost = 0
        days_until_delivery = 0
        pending_order = 0
        for day, daily_demand in enumerate(demand_array):
            if days_until_delivery == 0 and pending_order > 0:
                inventory += pending_order
                pending_order = 0
                
            inventory = max(0, inventory - daily_demand)
            total_holding_cost += inventory * H_daily
            
            if inventory <= ROP and pending_order == 0:
                pending_order = EOQ
                days_until_delivery = int(avg_lead_time)
                total_ordering_cost += ORDERING_COST
                
            if days_until_delivery > 0:
                days_until_delivery -= 1
                
        return total_holding_cost + total_ordering_cost

    initial_inv = ROP + (EOQ / 2)
    cost_naive = simulate_naive_strategy(test_demand, initial_inv)
    cost_optimized = simulate_optimized_strategy(test_demand, initial_inv)
    
    if cost_naive > 0:
        savings_pct = ((cost_naive - cost_optimized) / cost_naive) * 100
    else:
        savings_pct = 0
        
    simulation_results.append({
        'Category': category,
        'Unit_Price': round(unit_price, 2),
        'Avg_Daily_Demand': round(avg_daily_demand, 2),
        'EOQ': int(EOQ),
        'ROP': int(ROP),
        'Naive_Cost': round(cost_naive, 2),
        'Optimized_Cost': round(cost_optimized, 2),
        'Savings_Percentage': round(savings_pct, 2)
    })

sim_df = pd.DataFrame(simulation_results)
sim_df.to_csv("Optimization_Simulation_Results.csv", index=False)

avg_savings = sim_df['Savings_Percentage'].mean()
print(f"Simulation completed for {len(sim_df)} categories.")
print(f"Average Cost Savings across all categories: {avg_savings:.2f}%")
print("\nTop 5 Categories by Savings:")
print(sim_df.sort_values(by='Savings_Percentage', ascending=False).head(5))