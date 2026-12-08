## Value proposition

MaintainX turns 22 machine sensor readings into one clear answer: **does this machine need maintenance, how urgent is it, and how many hours of useful life are left?**

- **Simple:** one screen, no programming or machine learning knowledge needed.
- **Free and open:** it runs in a web browser, and the code is public on GitHub.
- **Fast:** check one machine by hand, or a whole CSV file of machines at once.
- **Careful:** it warns the user when a reading is outside the range the models learned from.
- **Built around calorimetry equipment:** it uses DSC (heat flow) and infrared temperature readings, which general-purpose tools do not focus on.

## Comparison with existing tools

| | **MaintainX (this project)** | **Siemens Senseye PdM** | **IBM Maximo Application Suite** | **MaintainX app (commercial)** |
| --- | --- | --- | --- | --- |
| What it is | University prediction tool | Predictive-maintenance product | Asset management platform | Maintenance work-order app |
| Main strength | Clear verdict from sensor readings | Real-time monitoring and alerts | Full asset lifecycle and inspections | Work orders and preventive maintenance |
| Aimed at | Labs, students, small plants | Large industrial companies | Large organisations | Plants and facilities of many sizes |
| Price | Free | From $7.50 per month, no free trial | From $3,150 per month | From $25 per user per month |
| Live sensors and alerts | No | Yes | Yes | Not stated |

Prices are as listed on Capterra in December 2026 and may change. The commercial products do far more than this project: they connect to live equipment, send alerts and manage work orders. MaintainX does not try to replace them. It is a simple, free starting point.

The commercial maintenance app above happens to use the same name. This project is a university project and is not related to it.

## Business and sustainability idea

This is an idea for the future. It is not built into the project.

- **Free for learning:** keep the current app free for universities and small labs, so students can try predictive maintenance without cost.
- **Paid plan for factories:** add live sensor connection, email alerts, saved history and user accounts, priced per machine per month.
- **Sustainability:** catching faults early can reduce wasted materials and energy and avoid emergency replacements, so equipment can last longer.

## Limitations

- **The data may not be real.** It comes from Kaggle. Its readings arrive exactly every 5 minutes across 30 machines, which looks like simulated data. The models have not been tested on real plant data, so the accuracy figures should not be assumed to hold in a real factory.
- **Short time span.** The data covers only 17 days, so the models cannot learn long-term wear.
- **Remaining useful life is the weakest result.** It is off by about 81 hours on average (R² = 0.84), less accurate than the maintenance and fault-state predictions.
- **No live connection.** Readings are typed in or uploaded as a CSV file. There are no live sensors, alerts or emails.
- **No accounts or storage.** Prediction history is kept only while the browser session is open.
- **Limited to this equipment.** The models expect the same 22 readings as the training data. Other equipment would need new data and retraining.
- **Warning or Critical only for flagged machines.** The fault state is decided only after a machine is flagged for maintenance.
- **An aid, not a replacement.** Results are estimates and should support a technician's judgement, not replace it.
