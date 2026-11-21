from CoolProp.CoolProp import PropsSI
import numpy as np
import matplotlib.pyplot as plt
import math

def mass_flow(area, c_discharge, p_up, t_up, p_down, model='Dyer', fluid='N2O'):

	"""
	Calculate injector mass flow rate using SPI, HEM, or Dyer.

	Parameters:
		area: Total orifice area (m^2)
		c_discharge: Dimensionless discharge coefficient
		p_up: Upstream pressure (Pa)
		t_up: Upstream temperature (K)
		p_down: Downstream pressure (Pa)
		model: "SPI", "HEM", or "Dyer"
		fluid: CoolProp fluid identifier

	Returns:
		Mass flow rate (kg/s)
	"""

	# Reject invalid inputs, raise error if necessary
	if area <= 0:
		raise ValueError("Orifice area must be positive.")

	if not 0 < c_discharge <= 1:
		raise ValueError("Discharge coefficient must be between 0 and 1.")

	if p_up <= 0 or p_down < 0:
		raise ValueError("Pressures must be physically valid.")

	if p_down > p_up:
		raise ValueError("Downstream pressure cannot exceed upstream pressure.")

	# Calculate mass flow rate differently based on chosen model
	if model == 'SPI':
		mass_flow_rate = spi_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid)
	elif model == 'HEM':
		mass_flow_rate = hem_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid)
	elif model == 'Dyer':
		mass_flow_rate = dyer_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid)
	else:
		raise ValueError(f"Unknown injector model: {model}")

	return mass_flow_rate

def spi_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid):
	density = PropsSI("D", "P", p_up, "T", t_up, fluid)

	return c_discharge * area * math.sqrt(2 * density * (p_up - p_down))

def hem_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid):
	entropy = PropsSI("S", "P", p_up, "T", t_up, fluid)
	
	enthalpy_up = PropsSI("H", "P", p_up, "T", t_up, fluid)
	enthalpy_down = PropsSI("H", "P", p_down, "S", entropy, fluid)

	density_down = PropsSI("D", "P", p_down, "S", entropy, fluid)

	return c_discharge * area * density_down * math.sqrt(2 * (enthalpy_up - enthalpy_down))

def dyer_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid):
	p_sat = PropsSI("P", "T", t_up, "Q", 0, fluid)

	k = math.sqrt((p_up - p_down) / (p_sat - p_down))

	spi = spi_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid)
	hem = hem_mass_flow(area, c_discharge, p_up, t_up, p_down, fluid)

	return (k * spi + hem)/(1 + k)

def coefficient_of_discharge(area, p_up, t_up, p_down, experimental_flow, model='Dyer', fluid='N2O'):

	"""
	Calculate coefficient of discharge using experimental mass flow data.

	Parameters:
		area: Total orifice area (m^2)
		p_up: Upstream pressures (Pa)
		t_up: Upstream temperatures (K)
		p_down: Downstream pressures (Pa)
		experimental_flow: Measured mass flow rates (kg/s)
		model: "SPI", "HEM", or "Dyer"
		fluid: CoolProp fluid identifier

	Returns:
		Coefficient of discharge
	"""

	# Calculate theoretical mass flow rates with Cd = 1
	ideal_flow = []

	for i in range(len(p_up)):
		flow = mass_flow(area, 1, p_up[i], t_up[i], p_down[i], model, fluid)
		ideal_flow.append(flow)

	# Convert to NumPy arrays
	x = np.array(ideal_flow)
	y = np.array(experimental_flow)

	# Calculate slope of trendline through origin
	slope = np.sum(x * y) / np.sum(x**2)

	c_discharge = slope

	graph_mass_flow(x, y, c_discharge)

	return c_discharge

def graph_mass_flow(ideal_flow, experimental_flow, c_discharge):

	x = np.arange(len(ideal_flow))

	plt.figure()

	plt.plot(x, experimental_flow, color="blue", label="Experimental Mass Flow")
	plt.plot(x, ideal_flow * c_discharge, color="red", linestyle="--", label=f"Theoretical Mass Flow (Cd: {c_discharge:.5f})")

	plt.xlabel("Data Point Index")
	plt.ylabel("Mass Flow Rate [kg/s]")
	plt.title("Experimental vs Theoretical Mass Flow")
	plt.legend()
	plt.grid(True)

	plt.show()

