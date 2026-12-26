"""Illustrative, hand-entered data. Not for real navigation."""
# name: (lat, lon, disruption probability, mean delay days if disrupted, toll USD)
NODES = {
 "Shanghai": (31.2,121.5,.08,1.5,0), "Singapore": (1.3,103.8,.07,1.0,0),
 "Colombo": (6.9,79.8,.05,1.0,0), "Mumbai": (18.9,72.8,.10,1.5,0),
 "Dubai": (25.0,55.1,.12,2.5,0), "Bab el-Mandeb": (12.6,43.3,.30,6.0,0),
 "Suez": (30.0,32.5,.08,2.0,400000), "Gibraltar": (36.0,-5.6,.03,.5,0),
 "Rotterdam": (51.9,4.5,.07,1.0,0), "Cape Town": (-34.0,18.4,.18,2.0,0),
 "Panama": (9.0,-79.6,.15,4.0,350000), "New York": (40.7,-74.0,.07,1.0,0),
 "Los Angeles": (33.7,-118.3,.10,2.0,0),
}
# approximate sailing distance in nautical miles
EDGES = [("Shanghai","Singapore",2250),("Singapore","Colombo",1570),("Colombo","Mumbai",890),
 ("Colombo","Bab el-Mandeb",2100),("Mumbai","Dubai",1200),("Mumbai","Bab el-Mandeb",1650),
 ("Dubai","Bab el-Mandeb",1700),("Bab el-Mandeb","Suez",1310),("Suez","Gibraltar",1950),
 ("Gibraltar","Rotterdam",1340),("Gibraltar","New York",3200),("Colombo","Cape Town",4400),
 ("Singapore","Cape Town",5600),("Mumbai","Cape Town",4600),("Cape Town","Rotterdam",6150),
 ("Cape Town","New York",6800),("Shanghai","Los Angeles",5700),("Los Angeles","Panama",2900),
 ("Panama","New York",2000),("Panama","Rotterdam",4800),("Rotterdam","New York",3400)]
CHOKEPOINTS = ["Bab el-Mandeb","Suez","Panama","Cape Town","Singapore","Gibraltar"]
