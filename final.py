import pandas as pd
df = pd.read_csv("DataCoSupplyChainDataset.csv", encoding='latin1')
df['Order_Date'] = pd.to_datetime(df['order date (DateOrders)']).dt.date
daily_demand = df.groupby(['Order_Date', 'Category Name'])['Order Item Quantity'].sum().reset_index()
daily_demand.rename(columns={'Order Item Quantity': 'Total_Daily_Demand'}, inplace=True)
daily_demand = daily_demand.sort_values(by=['Category Name', 'Order_Date'])
daily_demand.to_csv("Aggregated_Daily_Demand.csv", index=False)

print(daily_demand.head(10))